# Offline blog assets

These pinned, vendored assets are embedded by `render_planner_grpo_report.py` so the generated
article has no runtime dependency on a CDN:

- Chart.js 4.4.3 (`chart.umd.min.js`, MIT)
- KaTeX 0.16.11 (`katex.min.js`, `auto-render.min.js`, CSS and WOFF2 fonts, MIT)
- Literata variable Latin WOFF2 (SIL Open Font License 1.1)
- Source Sans 3 variable Latin WOFF2 (SIL Open Font License 1.1)
- IBM Plex Mono 400/500 Latin WOFF2 (SIL Open Font License 1.1)

The JavaScript and KaTeX distribution files come from the corresponding npm release tarballs.
The article fonts are the Latin subsets served by Google Fonts for the families and weights named
above. Source links and license notices remain in the package metadata and upstream projects.
