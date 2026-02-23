"""Backend infrastructure for simple two-diffusion transistor generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import gdstk

from gds_geometry import ProbePad, create_probe_pad


DimensionValue = float | int | str
Rectangle = tuple[float, float, float, float]


@dataclass(frozen=True)
class ContactSpec:
    """Declarative contact definition local to one diffusion region."""

    contact_name: str
    region: Literal["source", "drain", "left", "right", "top", "bottom"]
    x: DimensionValue
    y: DimensionValue
    width: DimensionValue
    height: DimensionValue


@dataclass
class ContactGeometry:
    """Resolved geometry for one contact stack (etch + metal)."""

    contact_name: str
    terminal_name: str
    region: Literal["source", "drain"]
    bbox: Rectangle
    etch_polygon: gdstk.Polygon
    metal_terminal: ProbePad


@dataclass
class TransistorStructure:
    """Generated transistor geometry and routable terminals."""

    transistor_id: str
    source_diffusion: gdstk.Polygon
    drain_diffusion: gdstk.Polygon
    gate_terminal: ProbePad
    contacts: dict[str, ContactGeometry]
    terminals: dict[str, ProbePad]
    metal_keepouts: list[Rectangle]


def create_transistor_structure(
    cell: gdstk.Cell,
    transistor_id: str,
    origin_x_um: float,
    origin_y_um: float,
    diffusion_size_x_um: float,
    diffusion_size_y_um: float,
    channel_length: DimensionValue,
    gate_overlap: DimensionValue,
    contacts: Sequence[ContactSpec],
    diffusion_layer: int = 20,
    diffusion_datatype: int = 0,
    etch_layer: int = 21,
    etch_datatype: int = 0,
    metal_layer: int = 1,
    metal_datatype: int = 0,
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    gate_terminal_name: str | None = None,
    prefix_contact_terminals: bool = True,
) -> TransistorStructure:
    """
    Build a two-diffusion transistor-like structure with gate and contact stacks.

    Channel length and gate overlap accept absolute values (um) or percentage strings:
    - horizontal orientation: percentages relative to diffusion X
    - vertical orientation: percentages relative to diffusion Y

    Contact x/width use diffusion X as reference; y/height use diffusion Y reference.
    """
    if not transistor_id:
        raise ValueError("transistor_id must be non-empty.")
    if diffusion_size_x_um <= 0 or diffusion_size_y_um <= 0:
        raise ValueError("diffusion_size_x_um and diffusion_size_y_um must be positive.")

    if orientation not in {"horizontal", "vertical"}:
        raise ValueError("orientation must be either 'horizontal' or 'vertical'.")

    channel_reference_um = diffusion_size_x_um if orientation == "horizontal" else diffusion_size_y_um
    channel_length_um = _resolve_dimension(
        channel_length,
        reference_um=channel_reference_um,
        label="channel_length",
    )
    gate_overlap_um = _resolve_dimension(
        gate_overlap,
        reference_um=channel_reference_um,
        label="gate_overlap",
    )
    if channel_length_um <= 0:
        raise ValueError("channel_length must resolve to a positive value.")
    if gate_overlap_um < 0:
        raise ValueError("gate_overlap must resolve to a non-negative value.")
    overlap_limit_um = diffusion_size_x_um if orientation == "horizontal" else diffusion_size_y_um
    if gate_overlap_um > overlap_limit_um:
        raise ValueError("gate_overlap exceeds allowed diffusion dimension for selected orientation.")

    if orientation == "horizontal":
        src_bbox = (
            origin_x_um,
            origin_y_um,
            origin_x_um + diffusion_size_x_um,
            origin_y_um + diffusion_size_y_um,
        )
        drn_bbox = (
            src_bbox[2] + channel_length_um,
            origin_y_um,
            src_bbox[2] + channel_length_um + diffusion_size_x_um,
            origin_y_um + diffusion_size_y_um,
        )
        gate_bbox = (
            src_bbox[2] - gate_overlap_um,
            origin_y_um,
            drn_bbox[0] + gate_overlap_um,
            origin_y_um + diffusion_size_y_um,
        )
    else:
        drn_bbox = (
            origin_x_um,
            origin_y_um,
            origin_x_um + diffusion_size_x_um,
            origin_y_um + diffusion_size_y_um,
        )
        src_bbox = (
            origin_x_um,
            drn_bbox[3] + channel_length_um,
            origin_x_um + diffusion_size_x_um,
            drn_bbox[3] + channel_length_um + diffusion_size_y_um,
        )
        gate_bbox = (
            origin_x_um,
            drn_bbox[3] - gate_overlap_um,
            origin_x_um + diffusion_size_x_um,
            src_bbox[1] + gate_overlap_um,
        )

    _validate_contact_specs(contacts)
    resolved_contacts = _resolve_contact_rectangles(
        transistor_id=transistor_id,
        contacts=contacts,
        src_bbox=src_bbox,
        drn_bbox=drn_bbox,
        diffusion_size_x_um=diffusion_size_x_um,
        diffusion_size_y_um=diffusion_size_y_um,
        gate_bbox=gate_bbox,
        orientation=orientation,
        prefix_contact_terminals=prefix_contact_terminals,
    )

    source_diffusion = gdstk.rectangle(
        (src_bbox[0], src_bbox[1]),
        (src_bbox[2], src_bbox[3]),
        layer=diffusion_layer,
        datatype=diffusion_datatype,
    )
    drain_diffusion = gdstk.rectangle(
        (drn_bbox[0], drn_bbox[1]),
        (drn_bbox[2], drn_bbox[3]),
        layer=diffusion_layer,
        datatype=diffusion_datatype,
    )
    cell.add(source_diffusion)
    cell.add(drain_diffusion)

    gate_name = gate_terminal_name or f"{transistor_id}_GATE"
    gate_terminal = _create_terminal_from_bbox(
        cell=cell,
        terminal_name=gate_name,
        bbox=gate_bbox,
        layer=metal_layer,
        datatype=metal_datatype,
    )

    contacts_out: dict[str, ContactGeometry] = {}
    terminals: dict[str, ProbePad] = {gate_terminal.pad_id: gate_terminal}
    metal_keepouts: list[Rectangle] = [gate_bbox]

    for resolved in resolved_contacts:
        etch_polygon = gdstk.rectangle(
            (resolved.bbox[0], resolved.bbox[1]),
            (resolved.bbox[2], resolved.bbox[3]),
            layer=etch_layer,
            datatype=etch_datatype,
        )
        cell.add(etch_polygon)

        metal_terminal = _create_terminal_from_bbox(
            cell=cell,
            terminal_name=resolved.terminal_name,
            bbox=resolved.bbox,
            layer=metal_layer,
            datatype=metal_datatype,
        )
        geometry = ContactGeometry(
            contact_name=resolved.contact_name,
            terminal_name=resolved.terminal_name,
            region=resolved.region,
            bbox=resolved.bbox,
            etch_polygon=etch_polygon,
            metal_terminal=metal_terminal,
        )
        contacts_out[geometry.terminal_name] = geometry
        terminals[geometry.terminal_name] = geometry.metal_terminal
        metal_keepouts.append(geometry.bbox)

    return TransistorStructure(
        transistor_id=transistor_id,
        source_diffusion=source_diffusion,
        drain_diffusion=drain_diffusion,
        gate_terminal=gate_terminal,
        contacts=contacts_out,
        terminals=terminals,
        metal_keepouts=metal_keepouts,
    )


@dataclass(frozen=True)
class _ResolvedContact:
    contact_name: str
    terminal_name: str
    region: Literal["source", "drain"]
    bbox: Rectangle


def _validate_contact_specs(contacts: Sequence[ContactSpec]) -> None:
    names = set()
    for contact in contacts:
        if not contact.contact_name:
            raise ValueError("Each contact must have a non-empty contact_name.")
        if contact.contact_name in names:
            raise ValueError(f"Duplicate contact_name detected: {contact.contact_name}")
        names.add(contact.contact_name)


def _resolve_contact_rectangles(
    transistor_id: str,
    contacts: Sequence[ContactSpec],
    src_bbox: Rectangle,
    drn_bbox: Rectangle,
    diffusion_size_x_um: float,
    diffusion_size_y_um: float,
    gate_bbox: Rectangle,
    orientation: Literal["horizontal", "vertical"],
    prefix_contact_terminals: bool,
) -> list[_ResolvedContact]:
    resolved: list[_ResolvedContact] = []
    for contact in contacts:
        region = _normalize_region(contact.region, orientation)
        region_bbox = src_bbox if region == "source" else drn_bbox

        w = _resolve_dimension(contact.width, diffusion_size_x_um, f"{contact.contact_name}.width")
        h = _resolve_dimension(contact.height, diffusion_size_y_um, f"{contact.contact_name}.height")
        x = _resolve_dimension(contact.x, diffusion_size_x_um, f"{contact.contact_name}.x")
        y = _resolve_dimension(contact.y, diffusion_size_y_um, f"{contact.contact_name}.y")
        if w <= 0 or h <= 0:
            raise ValueError(f"Contact {contact.contact_name} width/height must resolve positive.")
        if x < 0 or y < 0:
            raise ValueError(f"Contact {contact.contact_name} x/y must resolve non-negative.")

        bbox = (
            region_bbox[0] + x,
            region_bbox[1] + y,
            region_bbox[0] + x + w,
            region_bbox[1] + y + h,
        )
        _assert_rect_within(
            inner=bbox,
            outer=region_bbox,
            label=f"Contact {contact.contact_name}",
        )
        if _overlap_area(bbox, gate_bbox) > 0:
            raise ValueError(f"Illegal short: contact {contact.contact_name} overlaps gate.")

        terminal_name = (
            f"{transistor_id}_{contact.contact_name}"
            if prefix_contact_terminals
            else contact.contact_name
        )
        resolved.append(
            _ResolvedContact(
                contact_name=contact.contact_name,
                terminal_name=terminal_name,
                region=region,
                bbox=bbox,
            )
        )

    for i in range(len(resolved)):
        for j in range(i + 1, len(resolved)):
            if _overlap_area(resolved[i].bbox, resolved[j].bbox) > 0:
                raise ValueError(
                    f"Illegal short: contacts {resolved[i].contact_name} and "
                    f"{resolved[j].contact_name} overlap."
                )
    return resolved


def _normalize_region(
    region: str,
    orientation: Literal["horizontal", "vertical"],
) -> Literal["source", "drain"]:
    value = region.lower().strip()
    if value in {"source", "left"}:
        return "source"
    if value in {"drain", "right"}:
        return "drain"
    if orientation == "horizontal":
        raise ValueError(
            f"Unsupported contact region {region!r}. "
            "Use source/drain (or left/right) for horizontal orientation."
        )
    if value == "top":
        return "source"
    if value == "bottom":
        return "drain"
    raise ValueError(
        f"Unsupported contact region {region!r}. "
        "Use source/drain, top/bottom, or left/right."
    )


def _resolve_dimension(value: DimensionValue, reference_um: float, label: str) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("%"):
            pct = float(text[:-1].strip())
            return reference_um * pct / 100.0
        return float(text)
    raise TypeError(f"{label} must be float/int or percentage string (e.g. '15%').")


def _assert_rect_within(inner: Rectangle, outer: Rectangle, label: str, eps: float = 1e-9) -> None:
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    if ix0 < ox0 - eps or iy0 < oy0 - eps or ix1 > ox1 + eps or iy1 > oy1 + eps:
        raise ValueError(f"Illegal boundary: {label} is outside diffusion bounds.")


def _overlap_area(a: Rectangle, b: Rectangle) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ox = min(ax1, bx1) - max(ax0, bx0)
    oy = min(ay1, by1) - max(ay0, by0)
    if ox <= 0 or oy <= 0:
        return 0.0
    return ox * oy


def _create_terminal_from_bbox(
    cell: gdstk.Cell,
    terminal_name: str,
    bbox: Rectangle,
    layer: int,
    datatype: int,
) -> ProbePad:
    x0, y0, x1, y1 = bbox
    return create_probe_pad(
        cell=cell,
        pad_id=terminal_name,
        center_x_um=(x0 + x1) / 2.0,
        center_y_um=(y0 + y1) / 2.0,
        size_x_um=x1 - x0,
        size_y_um=y1 - y0,
        layer=layer,
        datatype=datatype,
    )
