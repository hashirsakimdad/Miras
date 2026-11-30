import type { Field } from "@/lib/schemas";

type Props = {
  field: Field;
  rawSrc: string;
  restoredSrc: string;
};

export default function GlyphDiff({ field, rawSrc, restoredSrc }: Props) {
  const [x, y, w, h] = field.bbox;
  const style = {
    objectFit: "none" as const,
    objectPosition: `-${x}px -${y}px`,
    width: w,
    height: h,
    maxWidth: "100%",
  };

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-2">
        <div className="rounded-[8px] border border-line bg-viewer-bg p-2">
          <p className="mb-1 text-[12px] text-muted">Before</p>
          <div className="flex min-h-16 items-center justify-center overflow-hidden opacity-60">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={rawSrc} alt="Raw crop" style={style} />
          </div>
        </div>
        <div className="rounded-[8px] border-2 border-amber bg-amber-bg p-2">
          <p className="mb-1 text-[12px] text-muted">Restored</p>
          <div className="flex min-h-16 items-center justify-center overflow-hidden">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={restoredSrc} alt="Restored crop" style={style} />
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
