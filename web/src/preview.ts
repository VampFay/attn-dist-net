const MAX_PREVIEW_EDGE = 2048;

/**
 * Decode a local image file into a sanitized PNG data URL via canvas re-encoding.
 * Returns null if the browser cannot decode the format (for example, TIFF in Chromium).
 */
export async function renderSafeImagePreview(file: File): Promise<string | null> {
  if (typeof createImageBitmap !== 'function' || typeof document === 'undefined') {
    return null;
  }
  let bitmap: ImageBitmap | null = null;
  try {
    bitmap = await createImageBitmap(file);
    const {width, height} = bitmap;
    if (width < 1 || height < 1) {
      return null;
    }
    const scale = Math.min(1, MAX_PREVIEW_EDGE / Math.max(width, height));
    const targetWidth = Math.max(1, Math.round(width * scale));
    const targetHeight = Math.max(1, Math.round(height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = targetWidth;
    canvas.height = targetHeight;
    const context = canvas.getContext('2d');
    if (!context) {
      return null;
    }
    context.drawImage(bitmap, 0, 0, targetWidth, targetHeight);
    return canvas.toDataURL('image/png');
  } catch {
    return null;
  } finally {
    bitmap?.close();
  }
}
