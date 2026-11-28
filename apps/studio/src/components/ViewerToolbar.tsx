import { IconToggleGroup, Select, Tooltip } from "@vitavision/ui";
import type { ComponentProps, ReactNode } from "react";

/** The one toolbar of the viewers: a wrapping row of groups of controls,
 * set apart by a hairline. Actions and toggles are icon buttons whose
 * tooltip names them; a choice with several values is a compact select. */
export function ViewerToolbar({
  label,
  children,
}: {
  /** Names the toolbar for assistive technology. */
  label: string;
  children: ReactNode;
}) {
  return (
    <div
      role="toolbar"
      aria-label={label}
      className="flex flex-wrap items-center gap-x-2 gap-y-1 [&>[role=group]+[role=group]]:border-l [&>[role=group]+[role=group]]:border-line [&>[role=group]+[role=group]]:pl-2"
    >
      {children}
    </div>
  );
}

/** One group of a `ViewerToolbar`. It carries its name for assistive
 * technology and draws no caption; with `tip` the name is also its tooltip,
 * for a group of words (a segmented control) rather than of icon buttons,
 * which each carry a tooltip of their own. */
export function ToolbarGroup({
  label,
  tip = false,
  children,
}: {
  label: string;
  tip?: boolean;
  children: ReactNode;
}) {
  const group = (
    <div role="group" aria-label={label} className="flex items-center gap-1">
      {children}
    </div>
  );
  return tip ? <Tooltip content={label}>{group}</Tooltip> : group;
}

/** A select in a toolbar: compact, its name in a tooltip (and its
 * accessible name) instead of a caption beside it. */
export function ToolbarSelect({
  label,
  className = "h-7 w-24 text-xs",
  ...props
}: Omit<ComponentProps<typeof Select>, "aria-label"> & { label: string }) {
  return (
    <Tooltip content={label}>
      <span className="inline-flex">
        <Select aria-label={label} className={className} {...props} />
      </span>
    </Tooltip>
  );
}

/** One layer a toolbar can switch on. */
export interface LayerToggle {
  /** Names the toggle (its tooltip and accessible name). */
  label: string;
  icon: ReactNode;
  checked: boolean;
  onChange: (on: boolean) => void;
  /** The toggle is there but cannot be pressed; `label` should say why. */
  disabled?: boolean;
  shortcut?: string;
}

/** The layers of a viewer as one strip of icon toggles (several can be on). */
export function LayerToggles({
  label,
  layers,
}: {
  label: string;
  layers: readonly (LayerToggle | false | undefined | null)[];
}) {
  const present = layers.filter((l): l is LayerToggle => !!l);
  if (present.length === 0) return null;
  return (
    <IconToggleGroup
      type="multiple"
      aria-label={label}
      size="sm"
      items={present.map((l) => ({
        value: l.label,
        label: l.label,
        icon: l.icon,
        disabled: l.disabled,
        shortcut: l.shortcut,
      }))}
      value={present.filter((l) => l.checked).map((l) => l.label)}
      onValueChange={(next) => {
        for (const l of present) {
          if (next.includes(l.label) !== l.checked) l.onChange(!l.checked);
        }
      }}
    />
  );
}
