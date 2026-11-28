import { NumberInput } from "@vitavision/ui";
import { Blend, Image as ImageIcon, MoveUpRight, Waves } from "lucide-react";
import type { ReactNode } from "react";
import {
  LayerToggles,
  ToolbarGroup,
  ToolbarSelect,
  type LayerToggle,
} from "../../../components/ViewerToolbar";
import { SEQUENTIAL_CHOICES, type ColormapChoice } from "./viewerModel";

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

/** The viewer's own toolbar groups, after the tab's: the colour map, the
 * range (automatic or a fixed top, so two maps share a scale) and the layers
 * a map offers. A signed quantity has the diverging map only. */
export function MapControls({
  signed,
  colormap,
  onColormap,
  fixedMax,
  autoTop,
  onFixed,
  unit,
  layers,
}: {
  signed: boolean;
  colormap: ColormapChoice;
  onColormap: (choice: ColormapChoice) => void;
  /** The fixed top of the range, `null` for automatic. */
  fixedMax: number | null;
  /** The top the automatic range has now, where a fixed one starts. */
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
      <ToolbarGroup label="Colours">
        <ToolbarSelect
          label="Colour map"
          value={signed ? "blueOrange" : colormap}
          onValueChange={(v) => onColormap((v || "auto") as ColormapChoice)}
          disabled={signed}
          options={
            signed
              ? [{ value: "blueOrange", label: "Blue–orange (signed)" }]
              : SEQUENTIAL_CHOICES.map((c) => ({
                  value: c,
                  label: c === "auto" ? "Automatic" : c,
                }))
          }
          className="h-7 w-36 text-xs"
        />
      </ToolbarGroup>
      <ToolbarGroup label="Range">
        <ToolbarSelect
          label="Range"
          value={fixedMax === null ? "auto" : "fixed"}
          onValueChange={(v) => onFixed(v === "fixed" ? autoTop : null)}
          options={[
            { value: "auto", label: "Auto range" },
            { value: "fixed", label: "Fixed top" },
          ]}
          className="h-7 w-28 text-xs"
        />
        {fixedMax !== null && (
          <NumberInput
            aria-label="Top of the range"
            value={fixedMax}
            min={0}
            unit={unit}
            onValueChange={(max) => max > 0 && onFixed(max)}
            className="h-7 w-24 text-xs"
          />
        )}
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
