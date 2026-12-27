import ExpoModulesCore
import UIKit

/// Ends the viewer once neither the view nor a running call needs it.
private final class ViewerHandle {
  let pointer: OpaquePointer?
  init() { pointer = igvm_create() }
  deinit { igvm_destroy(pointer) }
}

private final class MetalView: UIView {
  override class var layerClass: AnyClass { CAMetalLayer.self }
}

/// A Metal layer that Rust draws into. Touches go straight to the render thread; JavaScript only hears of taps.
class IgvView: ExpoView, UIGestureRecognizerDelegate {
  let onTap = EventDispatcher()
  private let viewer = ViewerHandle()
  private let worker = DispatchQueue(label: "igv.worker", qos: .userInitiated)
  private let metal = MetalView()
  private var attached = false

  required init(appContext: AppContext? = nil) {
    super.init(appContext: appContext)
    clipsToBounds = true
    addSubview(metal)

    let drag = UIPanGestureRecognizer(target: self, action: #selector(dragged))
    drag.maximumNumberOfTouches = 1
    let move = UIPanGestureRecognizer(target: self, action: #selector(moved))
    move.minimumNumberOfTouches = 2
    let pinch = UIPinchGestureRecognizer(target: self, action: #selector(pinched))
    let tap = UITapGestureRecognizer(target: self, action: #selector(tapped))
    for g in [drag, move, pinch, tap] {
      g.delegate = self
      metal.addGestureRecognizer(g)
    }
    let center = NotificationCenter.default
    center.addObserver(self, selector: #selector(hide), name: UIApplication.didEnterBackgroundNotification, object: nil)
    center.addObserver(self, selector: #selector(show), name: UIApplication.willEnterForegroundNotification, object: nil)
  }

  deinit {
    igvm_detach(viewer.pointer)
  }

  func inBackground(_ promise: Promise, _ work: @escaping (OpaquePointer?) -> UnsafeMutablePointer<CChar>?) {
    let viewer = self.viewer
    worker.async {
      let answer = work(viewer.pointer)
      defer { igvm_string_free(answer) }
      promise.resolve(answer.map { String(cString: $0) })
    }
  }

  func status() -> String? {
    let answer = igvm_status(viewer.pointer)
    defer { igvm_string_free(answer) }
    return answer.map { String(cString: $0) }
  }

  override func didMoveToWindow() {
    super.didMoveToWindow()
    if window == nil { hide() } else { show() }
  }

  override func layoutSubviews() {
    super.layoutSubviews()
    metal.frame = bounds
    show()
  }

  @objc private func hide() {
    if attached {
      attached = false
      igvm_detach(viewer.pointer)
    }
  }

  @objc private func show() {
    guard let screen = window?.screen, bounds.width > 0, bounds.height > 0 else { return }
    let scale = screen.nativeScale
    metal.contentScaleFactor = scale
    let width = UInt32(bounds.width * scale)
    let height = UInt32(bounds.height * scale)
    if attached {
      igvm_resize(viewer.pointer, width, height)
    } else {
      attached = true
      let layer = Unmanaged.passUnretained(metal.layer).toOpaque()
      igvm_attach(viewer.pointer, layer, width, height, Float(screen.maximumFramesPerSecond))
    }
  }

  override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
    igvm_touch(viewer.pointer)
    super.touchesBegan(touches, with: event)
  }

  @objc private func dragged(_ g: UIPanGestureRecognizer) {
    let k = metal.contentScaleFactor
    let t = g.translation(in: metal)
    g.setTranslation(.zero, in: metal)
    igvm_drag(viewer.pointer, t.x * k, t.y * k)
    if g.state == .ended {
      let v = g.velocity(in: metal)
      igvm_release(viewer.pointer, v.x * k, v.y * k)
    }
  }

  @objc private func moved(_ g: UIPanGestureRecognizer) {
    let k = metal.contentScaleFactor
    let t = g.translation(in: metal)
    g.setTranslation(.zero, in: metal)
    igvm_pinch(viewer.pointer, t.x * k, t.y * k, 1)
  }

  @objc private func pinched(_ g: UIPinchGestureRecognizer) {
    if g.state == .changed { igvm_pinch(viewer.pointer, 0, 0, g.scale) }
    g.scale = 1
  }

  @objc private func tapped(_ g: UITapGestureRecognizer) {
    let p = g.location(in: metal)
    onTap(["u": p.x / metal.bounds.width, "v": p.y / metal.bounds.height])
  }

  func gestureRecognizer(
    _ g: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer
  ) -> Bool {
    // Two fingers move and pinch at once.
    !(g is UITapGestureRecognizer) && !(other is UITapGestureRecognizer)
  }
}
