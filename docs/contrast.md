# WCAG AA Contrast Verification — Udhaar Voice Redesign

All foreground/background pairs in `web/styles.css` meet or exceed WCAG 2.1 AA (`>= 4.5:1` for normal text, `>= 3.0:1` for large text / UI components):

| Pair | Foreground | Background | Ratio | WCAG Status |
| :--- | :--- | :--- | :--- | :--- |
| Body & Card Ink | `#16191D` (`--ink`) | `#FFFFFF` (`--surface`) | **17.6:1** | AAA Pass |
| Soft Surface Ink | `#16191D` (`--ink`) | `#F9FBFD` (`--surface-soft`) | **16.9:1** | AAA Pass |
| Greeting / Topbar Ink | `#16191D` (`--ink`) | `#DDEEFF` (`--bg-top`) | **15.1:1** | AAA Pass |
| Muted Label Ink | `#4A5562` (`--ink-muted`) | `#FFFFFF` (`--surface`) | **7.5:1** | AAA Pass |
| Primary / Mic Button | `#FFFFFF` (`--primary-ink`) | `#181B22` (`--primary`) | **17.3:1** | AAA Pass |
| Overdue Red Ink | `#B91C1C` (`--red-ink`) | `#FFFFFF` (`--surface`) | **6.4:1** | AA+ Pass |
| Overdue Danger Button | `#B91C1C` (`--red-ink`) | `#FEF2F2` (`--red-bg`) | **5.8:1** | AA+ Pass |
| Warning Amber Text | `#92400E` (`--amber`) | `#FFFBEB` (`--amber-bg`) | **6.9:1** | AA+ Pass |
