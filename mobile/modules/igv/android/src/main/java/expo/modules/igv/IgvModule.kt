package expo.modules.igv

import expo.modules.kotlin.Promise
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class IgvModule : Module() {
  override fun definition() = ModuleDefinition {
    Name("Igv")

    View(IgvView::class) {
      Events("onTap")

      AsyncFunction("open") { view: IgvView, path: String, promise: Promise ->
        view.inBackground(promise) { IgvNative.nOpen(it, path) }
      }

      AsyncFunction("call") { view: IgvView, request: String, promise: Promise ->
        view.inBackground(promise) { IgvNative.nCall(it, request) }
      }

      AsyncFunction("status") { view: IgvView ->
        view.status()
      }

      OnViewDestroys { view: IgvView ->
        view.destroy()
      }
    }
  }
}
