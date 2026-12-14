import type { Field } from "@/lib/schemas";

type Props = {
  field: Field;
  rawSrc: string;
  restoredSrc: string;
  imageWidth?: number;
  imageHeight?: number;
};

/** The field's cell, scaled to fit the panel (Urdu is right-aligned, so a fixed-size crop showed blank paper). */
function Crop({ src, alt, field, imageWidth, imageHeight }: { src: string; alt: string; field: Field; imageWidth?: number; imageHeight?: number }) {
  const [x, y, w, h] = field.bbox;
  if (!w || !h) return <p className="text-[12px] text-muted">No crop</p>;
  if (!imageWidth || !imageHeight) {
    // eslint-disable-next-line @next/next/no-img-element
    return <img src={src} alt={alt} style={{ objectFit: "none", objectPosition: `-${x}px -${y}px`, width: w, height: h, maxWidth: "100%" }} />;
  }
  return (
    <div className="relative w-full overflow-hidden" style={{ aspectRatio: `${w} / ${h}` }}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={src}
        alt={alt}
        className="absolute max-w-none"
        style={{
          width: `${(imageWidth / w) * 100}%`,
          height: `${(imageHeight / h) * 100}%`,
          left: `${(-x / w) * 100}%`,
          top: `${(-y / h) * 100}%`,
        }}
      />
    </div>
  );
}

export default function GlyphDiff({ field, rawSrc, restoredSrc, imageWidth, imageHeight }: Props) {
  const rebuilt = field.flag === "reconstructed";
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-2">
        <div className="rounded-[8px] border border-line bg-viewer-bg p-2">
          <p className="mb-1 text-[12px] text-muted">Before</p>
          <div className="flex min-h-16 items-center justify-center overflow-hidden opacity-60">
            <Crop src={rawSrc} alt="Raw crop" field={field} imageWidth={imageWidth} imageHeight={imageHeight} />
          </div>
        </div>
        <div className={`rounded-[8px] border-2 p-2 ${rebuilt ? "border-amber bg-amber-bg" : "border-line bg-surface"}`}>
          <p className="mb-1 text-[12px] text-muted">{rebuilt ? "Restored (rebuilt)" : "Restored"}</p>
          <div className="flex min-h-16 items-center justify-center overflow-hidden">
            <Crop src={restoredSrc} alt="Restored crop" field={field} imageWidth={imageWidth} imageHeight={imageHeight} />
          </div>
        </div>
      </div>
      <p className="font-urdu text-center text-[22px]" dir="rtl">
        {field.restoredValue}
      </p>
      {field.reason ? <p className="text-[12px] text-muted">{field.reason}</p> : null}
    </div>
  );
}
