"use client";

import { FileImage, UploadSimple } from "@phosphor-icons/react";
import { useRef, useState } from "react";
import Button from "@/components/ui/Button";

type Props = {
  files: File[];
  onFiles: (files: File[]) => void;
  error?: string | null;
};

export default function Dropzone({ files, onFiles, error }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  function take(list: FileList | null) {
    if (!list?.length) return;
    onFiles(Array.from(list));
  }

  return (
    <div className="space-y-2">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          take(e.dataTransfer.files);
        }}
        className={[
          "flex flex-col items-center justify-center gap-3 rounded-[12px] border border-dashed px-6 py-10 text-center transition-soft",
          over ? "border-fg bg-surface-muted" : "border-line-strong bg-surface",
        ].join(" ")}
      >
        <UploadSimple size={20} weight="regular" className="text-muted" />
        <div>
          <p className="text-sm text-fg">Drop register photos here</p>
          <p className="mt-1 text-[12px] text-muted">JPG, PNG, TIFF. Phone photos are fine.</p>
        </div>
        <Button type="button" variant="outline" onClick={() => inputRef.current?.click()}>
          Choose files
        </Button>
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/tiff,.jpg,.jpeg,.png,.tif,.tiff"
          multiple
          className="hidden"
          onChange={(e) => take(e.target.files)}
        />
      </div>
      {files.length > 0 ? (
        <ul className="space-y-1.5">
          {files.map((f) => (
            <li
              key={`${f.name}-${f.size}`}
              className="flex items-center gap-2 rounded-[8px] border border-line bg-surface px-3 py-2 text-sm"
            >
              <FileImage size={16} weight="regular" className="text-muted" />
              <span className="truncate">{f.name}</span>
              <span className="ml-auto text-[12px] text-muted tabular">
                {(f.size / 1024 / 1024).toFixed(1)} MB
              </span>
            </li>
          ))}
        </ul>
      ) : null}
      {error ? <p className="text-sm text-danger">{error}</p> : null}
    </div>
  );
}
