package expo.modules.igv

import android.annotation.SuppressLint
import android.content.Context
import android.system.Os
import android.view.MotionEvent
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.VelocityTracker
import android.view.ViewConfiguration
import expo.modules.kotlin.AppContext
import expo.modules.kotlin.Promise
import expo.modules.kotlin.viewevent.EventDispatcher
import expo.modules.kotlin.views.ExpoView
import java.util.concurrent.Executors
import kotlin.math.hypot

/**
 * A surface that Rust draws into. Touches go straight to the render thread; JavaScript only hears of taps.
 *
 * `viewer` is used on the main thread, and by `worker`, which also ends it: `destroy` queues that behind whatever
 * is still running, so no call can outlive the viewer.
 */
@SuppressLint("ViewConstructor", "ClickableViewAccessibility")
class IgvView(context: Context, appContext: AppContext) : ExpoView(context, appContext), SurfaceHolder.Callback {
  private val onTap by EventDispatcher()
  private val worker = Executors.newSingleThreadExecutor()
  private val surface = SurfaceView(context)
  private var viewer: Long
  private var attached = false

  private val slop = ViewConfiguration.get(context).scaledTouchSlop
  private var velocity: VelocityTracker? = null
  private var fingers = 0
  private var lastX = 0f
  private var lastY = 0f
  private var lastSpan = 0f
  private var downX = 0f
  private var downY = 0f
  private var tapping = false

  init {
    // Where the engine keeps compiled pipelines between runs.
    Os.setenv("XDG_CACHE_HOME", context.cacheDir.path, true)
    viewer = IgvNative.nCreate()
    surface.holder.addCallback(this)
    surface.setOnTouchListener { _, event -> touched(event) }
    addView(surface, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
  }

  fun inBackground(promise: Promise, work: (Long) -> String?) {
    val v = viewer
    if (v == 0L) {
      promise.reject("ERR_IGV_CLOSED", "The viewer is closed", null)
      return
    }
    worker.execute {
      try {
        promise.resolve(work(v))
      } catch (e: Throwable) {
        promise.reject("ERR_IGV", e.message, e)
      }
    }
  }

  fun status(): String? = if (viewer == 0L) null else IgvNative.nStatus(viewer)

  fun destroy() {
    val v = viewer
    if (v == 0L) return
    detach()
    viewer = 0L
    worker.execute { IgvNative.nDestroy(v) }
    worker.shutdown()
  }

  private fun detach() {
    if (attached) {
      attached = false
      IgvNative.nDetach(viewer)
    }
  }

  override fun surfaceCreated(holder: SurfaceHolder) = Unit

  override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
    if (viewer == 0L) return
    if (attached) {
      IgvNative.nResize(viewer, width, height)
    } else {
      attached = true
      IgvNative.nAttach(viewer, holder.surface, width, height, display?.refreshRate ?: 60f)
    }
  }

  override fun surfaceDestroyed(holder: SurfaceHolder) = detach()

  private fun touched(e: MotionEvent): Boolean {
    if (viewer == 0L) return false
    when (e.actionMasked) {
      MotionEvent.ACTION_DOWN -> {
        parent?.requestDisallowInterceptTouchEvent(true)
        IgvNative.nTouch(viewer)
        velocity?.recycle()
        velocity = VelocityTracker.obtain()
        downX = e.x
        downY = e.y
        tapping = true
      }
      MotionEvent.ACTION_POINTER_DOWN -> tapping = false
      // The speed of a pinch must not turn into a fling when the last finger leaves.
      MotionEvent.ACTION_POINTER_UP -> velocity?.clear()
      MotionEvent.ACTION_MOVE -> moved(e)
      MotionEvent.ACTION_UP -> released(e)
    }
    velocity?.addMovement(e)
    if (e.actionMasked == MotionEvent.ACTION_UP || e.actionMasked == MotionEvent.ACTION_CANCEL) {
      velocity?.recycle()
      velocity = null
      fingers = 0
    } else {
      remember(e)
    }
    return true
  }

  private fun moved(e: MotionEvent) {
    val (x, y, span) = centre(e)
    // After a finger is added or lifted the centre jumps; that is not a movement.
    if (e.pointerCount != fingers) return
    if (tapping) {
      if (hypot(e.x - downX, e.y - downY) < slop) return
      tapping = false
    }
    val dx = (x - lastX).toDouble()
    val dy = (y - lastY).toDouble()
    if (fingers == 1) {
      IgvNative.nDrag(viewer, dx, dy)
    } else {
      val zoom = if (lastSpan > 0f && span > 0f) (span / lastSpan).toDouble() else 1.0
      IgvNative.nPinch(viewer, dx, dy, zoom)
    }
  }

  private fun released(e: MotionEvent) {
    if (tapping) {
      if (e.eventTime - e.downTime < ViewConfiguration.getLongPressTimeout() && width > 0 && height > 0) {
        onTap(mapOf("u" to e.x / width, "v" to e.y / height))
      }
    } else if (fingers == 1) {
      velocity?.let {
        it.addMovement(e)
        it.computeCurrentVelocity(1000)
        IgvNative.nRelease(viewer, it.xVelocity.toDouble(), it.yVelocity.toDouble())
      }
    }
  }

  /** Remembers where the fingers are that stay down after this event. */
  private fun remember(e: MotionEvent) {
    val leaving = if (e.actionMasked == MotionEvent.ACTION_POINTER_UP) e.actionIndex else -1
    // While a drag is still a possible tap, keep the start so that no movement is lost.
    if (tapping && e.actionMasked == MotionEvent.ACTION_MOVE) return
    val (x, y, span) = centre(e, leaving)
    lastX = x
    lastY = y
    lastSpan = span
    fingers = e.pointerCount - if (leaving >= 0) 1 else 0
  }

  /** The centre of the fingers, and their mean distance from it. */
  private fun centre(e: MotionEvent, without: Int = -1): Triple<Float, Float, Float> {
    val on = (0 until e.pointerCount).filter { it != without }
    val x = on.sumOf { e.getX(it).toDouble() } / on.size
    val y = on.sumOf { e.getY(it).toDouble() } / on.size
    val span = on.sumOf { hypot(e.getX(it) - x, e.getY(it) - y) } / on.size
    return Triple(x.toFloat(), y.toFloat(), span.toFloat())
  }
}
