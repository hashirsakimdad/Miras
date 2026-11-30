type Stat = { label: string; value: string; ok?: boolean };

type Props = {
  stats: Stat[];
};

export default function StatStrip({ stats }: Props) {
  return (
    <div className="grid grid-cols-2 gap-px overflow-hidden rounded-[12px] border border-line bg-line sm:grid-cols-4">
      {stats.map((stat) => (
        <div key={stat.label} className="bg-surface px-4 py-3">
          <p className="text-[12px] text-muted">{stat.label}</p>
          <p
            className={[
              "mt-1 text-[16px] font-semibold tabular",
              stat.ok === false ? "text-danger" : stat.ok ? "text-ok" : "text-fg",
            ].join(" ")}
          >
            {stat.value}
          </p>
        </div>
      ))}
    </div>
  );
}
