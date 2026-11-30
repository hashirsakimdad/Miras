import { Check, CircleDashed } from "@phosphor-icons/react";
import type { PipelineStep } from "@/lib/schemas";
import Card from "@/components/ui/Card";

type Props = {
  filename: string;
  timeLeft: string;
  previewUrl: string;
  steps: PipelineStep[];
};

export default function PipelineSteps({ filename, timeLeft, previewUrl, steps }: Props) {
  return (
    <Card className="overflow-hidden">
      <div className="flex items-center justify-between border-b border-line px-4 py-3">
        <div>
          <p className="text-sm font-medium">{filename}</p>
          <p className="text-[12px] text-muted tabular">{timeLeft}</p>
        </div>
      </div>
      <div className="bg-viewer-bg p-3">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={previewUrl}
          alt="Page preview"
          className="mx-auto max-h-56 w-full object-contain"
        />
      </div>
      <ol className="divide-y divide-line">
        {steps.map((step) => (
          <li key={step.id} className="flex items-center gap-3 px-4 py-3">
            <StepIcon status={step.status} />
            <span className="text-sm">{step.label}</span>
            <span className="ml-auto text-[12px] text-muted tabular">{step.detail}</span>
          </li>
        ))}
      </ol>
    </Card>
  );
}

function StepIcon({ status }: { status: PipelineStep["status"] }) {
  if (status === "done") {
    return <Check size={16} weight="regular" className="text-ok" aria-label="done" />;
  }
  if (status === "running") {
    return (
      <span
        className="h-4 w-4 rounded-full border-2 border-line-strong border-t-fg animate-spin-soft"
        aria-label="running"
      />
    );
  }
  return <CircleDashed size={16} weight="regular" className="text-muted" aria-label="waiting" />;
}
