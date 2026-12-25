package expo.modules.igv

import android.view.Surface

/** The entry points of crates/igv-mobile. A viewer is a `Long`, 0 when there is none. */
internal object IgvNative {
  init {
    System.loadLibrary("igv_mobile")
  }

  @JvmStatic external fun nCreate(): Long
  @JvmStatic external fun nDestroy(viewer: Long)
  @JvmStatic external fun nAttach(viewer: Long, surface: Surface, width: Int, height: Int, refreshHz: Float)
  @JvmStatic external fun nResize(viewer: Long, width: Int, height: Int)

  /** Returns once nothing draws into the surface any more. */
  @JvmStatic external fun nDetach(viewer: Long)
  @JvmStatic external fun nTouch(viewer: Long)
  @JvmStatic external fun nDrag(viewer: Long, dx: Double, dy: Double)
  @JvmStatic external fun nPinch(viewer: Long, dx: Double, dy: Double, zoom: Double)
  @JvmStatic external fun nRelease(viewer: Long, vx: Double, vy: Double)

  /** Both wait for the result: never call them on the main thread. */
  @JvmStatic external fun nOpen(viewer: Long, path: String): String?
  @JvmStatic external fun nCall(viewer: Long, request: String): String?
  @JvmStatic external fun nStatus(viewer: Long): String?
}
