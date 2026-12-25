import ExpoModulesCore

public class IgvModule: Module {
  public func definition() -> ModuleDefinition {
    Name("Igv")

    View(IgvView.self) {
      Events("onTap")

      AsyncFunction("open") { (view: IgvView, path: String, promise: Promise) in
        view.inBackground(promise) { igvm_open($0, path) }
      }

      AsyncFunction("call") { (view: IgvView, request: String, promise: Promise) in
        view.inBackground(promise) { igvm_call($0, request) }
      }

      AsyncFunction("status") { (view: IgvView) -> String? in
        view.status()
      }
    }
  }
}
