import { CAPTURE } from '../config';

export interface FrameCapture {
  toDataURL(mimeType?: string, quality?: number): string;
}

export function createFrameCapture(
  canvas: HTMLCanvasElement,
  renderNow: () => void,
): FrameCapture {
  return {
    toDataURL(mimeType = CAPTURE.mimeType, quality = CAPTURE.quality): string {
      renderNow();
      return canvas.toDataURL(mimeType, quality);
    },
  };
}
