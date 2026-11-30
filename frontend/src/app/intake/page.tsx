"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { createBatch, getBatch } from "@/lib/api";
import BatchQueue from "@/components/intake/BatchQueue";
import Dropzone from "@/components/intake/Dropzone";
import MetadataForm, { type BatchMeta } from "@/components/intake/MetadataForm";
import PipelineSteps from "@/components/intake/PipelineSteps";
import Button from "@/components/ui/Button";

export default function IntakePage() {
  const [meta, setMeta] = useState<BatchMeta>({
    mauza: "Kotla",
    tehsil: "Haripur",
    year: "1968-69",
    jamabandiNo: "JB-1968-042",
  });
  const [files, setFiles] = useState<File[]>([]);
  const [batchId, setBatchId] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const create = useMutation({
    mutationFn: () => createBatch({ ...meta, files }),
    onSuccess: (res) => {
      setBatchId(res.id);
      setUploadError(null);
    },
    onError: () => setUploadError("Upload failed. Check the file type and try again."),
  });

  const batchQuery = useQuery({
    queryKey: ["batch", batchId],
    queryFn: () => getBatch(batchId!),
    enabled: !!batchId,
    refetchInterval: 1500,
  });

  const batch = batchQuery.data;

  return (
    <div className="grid gap-4 lg:grid-cols-3">
      <section className="space-y-4">
        <h1 className="text-[26px] font-semibold tracking-[-0.02em]">New register batch</h1>
        <Dropzone files={files} onFiles={setFiles} error={uploadError} />
        <MetadataForm value={meta} onChange={setMeta} />
        <Button
          className="w-full"
          disabled={!files.length || create.isPending}
          onClick={() => create.mutate()}
        >
          {create.isPending ? "Starting…" : "Start processing"}
        </Button>
      </section>

      <section>
        {batch?.currentFile ? (
          <PipelineSteps
            filename={batch.currentFile.filename}
            timeLeft={batch.currentFile.timeLeft}
            previewUrl={batch.currentFile.previewUrl}
            steps={batch.steps}
          />
        ) : (
          <div className="rounded-[12px] border border-line bg-surface p-6">
            <div className="mb-4 h-6 w-40 animate-pulse rounded bg-surface-muted" />
            <div className="mb-4 h-40 animate-pulse rounded-[8px] bg-viewer-bg" />
            <div className="space-y-3">
              {Array.from({ length: 7 }).map((_, i) => (
                <div key={i} className="h-8 animate-pulse rounded bg-surface-muted" />
              ))}
            </div>
            <p className="mt-4 text-center text-sm text-muted">
              Upload files to watch the cleanup pipeline.
            </p>
          </div>
        )}
      </section>

      <section>
        {batch ? (
          <BatchQueue items={batch.items} />
        ) : (
          <div className="rounded-[12px] border border-line bg-surface px-4 py-16 text-center text-sm text-muted">
            No batches yet. Start one from the left.
          </div>
        )}
      </section>
    </div>
  );
}
