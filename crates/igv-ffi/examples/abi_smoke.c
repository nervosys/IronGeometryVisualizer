/*
 * Minimal C smoke example for IronGeometryVisualizer's C ABI (`igv_ffi`).
 *
 * Build (after `cargo build -p igv-ffi --release`):
 *   cc examples/abi_smoke.c -Iinclude -L../../target/release -ligv_ffi -o abi_smoke
 */
#include "igv.h"
#include <stdio.h>

int main(int argc, char **argv) {
    printf("igv_ffi version: %s\n", igv_version());
    IgvSession *s = igv_session_new();
    if (!s) {
        fprintf(stderr, "failed to create IgvSession\n");
        return 1;
    }

    char *desc = igv_describe(s);
    if (desc) {
        printf("describe bytes: %zu\n", (size_t)snprintf(NULL, 0, "%s", desc));
        igv_string_free(desc);
    }

    if (argc > 1) {
        char req[1024];
        snprintf(req, sizeof(req), "{\"name\":\"open\",\"arguments\":{\"path\":\"%s\"}}", argv[1]);
        char *open_res = igv_call(s, req);
        if (open_res) {
            printf("open: %s\n", open_res);
            igv_string_free(open_res);
        }

        size_t png_len = 0;
        uint8_t *png = igv_render_png(s, "{\"width\":640,\"height\":480}", &png_len);
        if (png) {
            printf("rendered PNG: %zu bytes\n", png_len);
            igv_bytes_free(png, png_len);
        } else {
            fprintf(stderr, "render failed: %s\n", igv_last_error(s));
        }
    }

    igv_session_free(s);
    return 0;
}
