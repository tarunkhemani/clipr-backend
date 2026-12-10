# Caption font

The inherited `BebasNeue.ttf` identifies itself as **Bebas Neue, Version 2.000**.
Its embedded copyright is:

> Copyright 2019 The Bebas Neue Project Authors (https://github.com/dharmatype/Bebas-Neue)

The embedded license specifies SIL Open Font License 1.1. The accompanying
[OFL.txt](OFL.txt) was retrieved on 2026-11-16 from the project's
[license](https://github.com/dharmatype/Bebas-Neue/blob/master/OFL.txt), which
also carries the upstream 2010 Dharma Type notice. Both notices are retained.

Font SHA-256: `08e4623805102d819f58601e46e345648846075e363b2ceb23313c2d1c83ec73`.
No font bytes were changed in P04.

Clipr uses the configured face when it covers the cue. For mixed Hindi and Latin
text that needs another face, the renderer measures the cue and paints it with
the bundled Noto Sans Devanagari. Libass applies complex shaping. A cue with
characters missing from both faces reports a glyph error.

Noto Sans Devanagari is distributed under the SIL Open Font License 1.1. Its
SHA-256 is `14ec4af41f27482216d1c2229f417ff9b1425e1babb014e57d1d40d03229853e`.
[Upstream font](https://github.com/google/fonts/tree/main/ofl/notosansdevanagari) · [License](NotoSansDevanagari-OFL.txt)
