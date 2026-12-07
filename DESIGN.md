# Argus design system

Direction: **mission briefing**. A dark, technical console that reads like a flight-ops report: one claim, one
number that proves it, then the evidence. Colours carry meaning (ember = Argus, blue = today's satellites), never
decoration. Same palette as the slide deck. Dark only.

Not based on comparisons with other sites (UXKIN was not connected); derived from the existing brand and deck.

## Colour

| Token | Value | Role |
|---|---|---|
| `--bg` | `#070B14` | Page background |
| `--surface` | `#0E1524` | Cards, stat tiles, panels |
| `--surface-2` | `#141D30` | Raised areas inside cards, sidebar (Streamlit secondary background) |
| `--border` | `#22304A` | 1px borders and dividers |
| `--text` | `#E8ECF2` | Body text and numbers (15:1 on `--bg`) |
| `--text-muted` | `#9AA6B8` | Secondary text, captions (7.6:1 on `--surface`) |
| `--text-faint` | `#7D8AA3` | Labels and axis ticks only (5.3:1 on `--bg`) |
| `--ember` | `#FF6B2C` | Primary. Argus, its passes and results, active tab, links in content |
| `--amber` | `#FFB547` | The only accent. Key numbers inside text, section numbers |
| `--blue` | `#5AA9E6` | Data colour: today's satellites, baselines and ground stations |
| `--green` | `#3DDC97` | Success: improvements, "real" data |
| `--red` | `#F2545B` | Errors only |

Rules: ember is never used for body text. Every coloured value also carries a text label, so colour is never the
only signal. One accent (amber) per view.

## Typography

| Role | Family | Size / line height | Weight |
|---|---|---|---|
| Display (hero claim) | Space Grotesk | 40 / 46 (28 / 34 on phones) | 600 |
| Lead number | JetBrains Mono | 56 / 56 (40 on phones) | 600 |
| H2 section | Space Grotesk | 24 / 30 | 600 |
| H3 | Space Grotesk | 18 / 24 | 600 |
| Body | Inter | 16 / 24 | 400, 600 |
| Small / captions | Inter | 14 / 20 | 400 |
| Label | Inter, uppercase, +0.08em | 12 / 16 | 600 |
| Data (numbers, times, coordinates) | JetBrains Mono, tabular figures | inherits | 500 |

Body lines max 72 characters (`max-width: 68ch` on prose).

## Spacing, width, shape

- 8-point scale: 4, 8, 12, 16, 24, 32, 48, 64.
- Section gap 48; card padding 16–24; grid gap 12 (phone) / 16 (desktop).
- Content max width 1240px.
- Radius: 6 (chips, pills), 10 (tiles, inputs), 14 (hero panel). No shadows; depth comes from surface + border.

## Components

- **Hero**: label, display claim, one-sentence explanation, and the lead stat panel (today vs Argus). The claim
  and the lead number are the first thing on every screen size.
- **Gap timeline**: the 24-hour SVG; blue = today's passes, ember = Argus passes, ember tint = fire peak.
- **Stat tile**: label, mono value, one line of comparison. Four in a row on desktop, two per row on phones.
- **Provenance line**: one quiet line with data source, epoch, hotspot count, orbit model, with a green beacon when
  the data is a real run. Replaces separate chips and status boxes.
- **Step row**: numbered pipeline steps, five across on desktop, stacked on phones.
- **Tabs**: six, in story order: How it works, Live fire map, Coverage, Onboard AI, Downlink, Data and log.
  Active tab underlined in ember.
- **Links**: ember, underlined on hover; visible 2px ember focus ring on all interactive elements.

## Imagery and icons

No icon set or illustrations: the data is the imagery (maps, the gap timeline, satellite chips). No emoji in the
UI. Satellite image chips are shown at integer scale with captions.
