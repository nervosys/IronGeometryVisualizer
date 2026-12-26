// The C interface of crates/igv-mobile (src/apple.rs). Keep the two in step.
#pragma once
#include <stdint.h>

typedef struct IgvViewer IgvViewer;

IgvViewer *_Nullable igvm_create(void);
void igvm_destroy(IgvViewer *_Nullable viewer);
// `layer` is a CAMetalLayer that stays alive until igvm_detach returns.
void igvm_attach(const IgvViewer *_Nullable viewer, void *_Nonnull layer, uint32_t width, uint32_t height, float refresh_hz);
void igvm_resize(const IgvViewer *_Nullable viewer, uint32_t width, uint32_t height);
void igvm_detach(const IgvViewer *_Nullable viewer);
void igvm_touch(const IgvViewer *_Nullable viewer);
void igvm_drag(const IgvViewer *_Nullable viewer, double dx, double dy);
void igvm_pinch(const IgvViewer *_Nullable viewer, double dx, double dy, double zoom);
void igvm_release(const IgvViewer *_Nullable viewer, double vx, double vy);
// These wait for the result: never call open or call on the main thread. Free the answers with igvm_string_free.
char *_Nullable igvm_open(const IgvViewer *_Nullable viewer, const char *_Nonnull path);
char *_Nullable igvm_call(const IgvViewer *_Nullable viewer, const char *_Nonnull request);
char *_Nullable igvm_status(const IgvViewer *_Nullable viewer);
void igvm_string_free(char *_Nullable text);
