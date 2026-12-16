import type {
  InputHTMLAttributes,
  LabelHTMLAttributes,
  SelectHTMLAttributes,
  TextareaHTMLAttributes,
} from "react";
import { cn } from "../lib/cn.ts";

const FIELD_BASE =
  "w-full rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-elevated)] text-sm text-[var(--fg-primary)] placeholder:text-[var(--fg-muted)] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--border-strong)] focus-visible:border-[var(--border-strong)] disabled:opacity-45 disabled:cursor-not-allowed";

export type LabelProps = LabelHTMLAttributes<HTMLLabelElement>;

export function Label({ className, htmlFor, children, ...rest }: LabelProps) {
  return (
    <label
      htmlFor={htmlFor}
      className={cn("block text-xs font-medium text-[var(--fg-secondary)] select-none", className)}
      {...rest}
    >
      {children}
    </label>
  );
}

export type InputProps = InputHTMLAttributes<HTMLInputElement>;

export function Input({ className, ...rest }: InputProps) {
  return <input className={cn(FIELD_BASE, "h-9 px-3", className)} {...rest} />;
}

export type TextareaProps = TextareaHTMLAttributes<HTMLTextAreaElement>;

export function Textarea({ className, ...rest }: TextareaProps) {
  return <textarea className={cn(FIELD_BASE, "px-3 py-2 leading-relaxed", className)} {...rest} />;
}

export type SelectProps = SelectHTMLAttributes<HTMLSelectElement>;

export function Select({ className, ...rest }: SelectProps) {
  return <select className={cn(FIELD_BASE, "h-9 px-2.5", className)} {...rest} />;
}

export interface SwitchProps {
  id?: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  disabled?: boolean;
  label?: string;
  className?: string;
}

/** Accessible monochrome toggle switch (`role="switch"`). */
export function Switch({
  id,
  checked,
  onCheckedChange,
  disabled = false,
  label,
  className,
}: SwitchProps) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onCheckedChange(!checked)}
      className={cn(
        "relative inline-flex h-5 w-9 shrink-0 items-center rounded-[var(--radius-sm)] border transition-colors cursor-pointer",
        "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--border-strong)]",
        "disabled:opacity-45 disabled:cursor-not-allowed",
        checked
          ? "border-[var(--border-strong)] bg-[var(--accent-primary)]"
          : "border-[var(--border-default)] bg-[var(--surface-subtle)]",
        className,
      )}
    >
      <span
        aria-hidden="true"
        className={cn(
          "pointer-events-none block h-3.5 w-3.5 rounded-[var(--radius-xs)] transition-transform",
          checked
            ? "translate-x-[18px] bg-[var(--accent-fg)]"
            : "translate-x-[2px] bg-[var(--fg-primary)]",
        )}
      />
    </button>
  );
}
