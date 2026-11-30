import type { Page } from "@/lib/schemas";

type Props = {
  page: Page;
};

export default function ChecksList({ page }: Props) {
  const items = [
    {
      label: "Shares add up",
      value: page.checks.shareSum,
      ok: page.checks.shareOk,
    },
    {
      label: "Area matches khewat",
      value: `${page.checks.area.kanal}-${page.checks.area.marla}-${page.checks.area.sarsahi}`,
      ok: page.checks.areaOk,
    },
    {
      label: "Original pixels",
      value: `${(page.originalPixelRatio * 100).toFixed(1)}%`,
      ok: page.originalPixelRatio >= 0.9,
    },
  ];

  return (
    <ul className="space-y-2">
      {items.map((item) => (
        <li
          key={item.label}
          className="flex items-center justify-between rounded-[8px] border border-line px-3 py-2"
        >
          <span className="text-sm">{item.label}</span>
          <span className={`tabular text-sm font-medium ${item.ok ? "text-ok" : "text-danger"}`}>
            {item.value}
          </span>
        </li>
      ))}
    </ul>
  );
}
