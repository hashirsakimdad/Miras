import type { BatchItemStatus, RecordStatus } from "@/lib/schemas";

type Props = {
  status: RecordStatus | BatchItemStatus | string;
};

export default function StatusText({ status }: Props) {
  const tone =
    status === "sealed" || status === "Ready to review" || status === "ok"
      ? "text-ok"
      : status === "in_review" ||
          status === "Processing" ||
          status === "Queued" ||
          status === "reconstructed"
        ? "text-amber"
        : status === "needs_manual_entry" ||
            status === "math_error" ||
            status === "illegible"
          ? "text-danger"
          : "text-muted";

  const label =
    status === "needs_manual_entry"
      ? "Needs manual entry"
      : status === "in_review"
        ? "In review"
        : status;

  return <span className={`text-sm font-medium ${tone}`}>{label}</span>;
}
