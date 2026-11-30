import { Checkbox, NumberInput } from "@vitavision/ui";
import { Blend, Image as ImageIcon, MoveUpRight, Waves } from "lucide-react";
import type { ReactNode } from "react";
import {
  LayerToggles,
  ToolbarGroup,
  type LayerToggle,
} from "../../../components/ViewerToolbar";

/** One switch of the layers group: whether it is on, and why it is off the
 * table when it cannot be. */
export interface LayerSwitch {
  checked: boolean;
  onChange: (on: boolean) => void;
  /** The switch is there but cannot be turned on. */
  disabled?: boolean;
  title: string;
  /** The switch's own words, where "Fade not significant" does not fit. */
  label?: string;
}

/** The viewer's own toolbar groups, after the tab's: the range (automatic,
 * or a fixed top so two maps share a scale) and the layers a map offers.
 * The colour map is not a choice: it follows the quantity and the image. */
export function MapControls({
  fixedMax,
  autoTop,
  onFixed,
  unit,
  layers,
}: {
  /** The fixed top of the range, `null` for automatic. */
  fixedMax: number | null;
  /** The top the automatic range has now: shown while it is automatic, and
   * where a fixed one starts. */
  autoTop: number;
  onFixed: (max: number | null) => void;
  unit: string;
  layers: {
    iso?: LayerSwitch;
    arrows?: LayerSwitch;
    mask?: LayerSwitch;
    image?: LayerSwitch;
  };
}) {
  /** A layer's toggle: when it cannot be pressed its reason is its name. */
  const toggle = (
    name: string,
    icon: ReactNode,
    layer: LayerSwitch | undefined,
  ): LayerToggle | undefined =>
    layer && {
      label: layer.disabled ? `${name} (${layer.title})` : name,
      icon,
      checked: layer.checked,
      onChange: layer.onChange,
      disabled: layer.disabled ?? false,
    };
  return (
    <>
      <ToolbarGroup
        label="Top of the colour range: automatic, or a fixed value so two maps share a scale"
        tip
      >
        <Checkbox
          checked={fixedMax === null}
          onCheckedChange={(auto) => onFixed(auto ? null : autoTop)}
          label={<span className="text-xs">Auto</span>}
          className="items-center gap-1.5 [&>span:first-child]:mt-0"
        />
        <span className="w-24">
          <NumberInput
            aria-label="Top of the range"
            value={fixedMax ?? autoTop}
            min={0}
            unit={unit}
            disabled={fixedMax === null}
            onValueChange={(max) => max > 0 && onFixed(max)}
            className="h-7 text-xs"
          />
        </span>
      </ToolbarGroup>
      <LayerToggles
        label="Layers"
        layers={[
          toggle("Iso-lines", <Waves />, layers.iso),
          toggle("Arrows", <MoveUpRight />, layers.arrows),
          toggle(layers.mask?.label ?? "Fade not significant", <Blend />, layers.mask),
          toggle("Image", <ImageIcon />, layers.image),
        ]}
      />
    </>
  );
}
