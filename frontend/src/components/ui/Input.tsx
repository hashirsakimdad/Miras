import { InputHTMLAttributes, TextareaHTMLAttributes, forwardRef } from "react";

type InputProps = InputHTMLAttributes<HTMLInputElement> & {
  label?: string;
  hint?: string;
};

export const Input = forwardRef<HTMLInputElement, InputProps>(function Input(
  { className = "", label, hint, id, ...props },
  ref,
) {
  const inputId = id || props.name;
  return (
    <label className="block space-y-1.5">
      {label ? (
        <span className="block text-sm text-fg">{label}</span>
      ) : null}
      <input
        ref={ref}
        id={inputId}
        className={[
          "min-h-11 w-full rounded-[8px] border border-line bg-surface px-3 text-sm text-fg placeholder:text-muted transition-soft",
          className,
        ].join(" ")}
        {...props}
      />
      {hint ? <span className="block text-[12px] text-muted">{hint}</span> : null}
    </label>
  );
});

type AreaProps = TextareaHTMLAttributes<HTMLTextAreaElement> & {
  label?: string;
};

export const TextArea = forwardRef<HTMLTextAreaElement, AreaProps>(function TextArea(
  { className = "", label, id, ...props },
  ref,
) {
  const inputId = id || props.name;
  return (
    <label className="block space-y-1.5">
      {label ? <span className="block text-sm text-fg">{label}</span> : null}
      <textarea
        ref={ref}
        id={inputId}
        className={[
          "min-h-24 w-full resize-y rounded-[8px] border border-line bg-surface px-3 py-2 text-sm text-fg placeholder:text-muted transition-soft",
          className,
        ].join(" ")}
        {...props}
      />
    </label>
  );
});
