# Shape Detector

TypeScript web app for detecting and classifying geometric shapes in rasterized images.

Detected shape classes:
- circle
- triangle
- rectangle
- pentagon
- star

## Requirements

- Node.js 16+
- npm

## Quick Start

```bash
npm install
npm run dev
```

Open the local URL shown by Vite (usually `http://localhost:5173/` or next available port).

## Available Scripts

```bash
npm run dev      # Start dev server
npm run build    # Type-check and build production bundle
npm run preview  # Preview production build
```

## Project Layout

```text
shape-detector-main/
├── ground_truth.json
├── index.html
├── package.json
├── src/
│   ├── main.ts                # Shape detection pipeline and app bootstrap
│   ├── evaluation.ts          # Evaluation flow and scoring UI
│   ├── evaluation-utils.ts    # Metric calculations
│   ├── evaluation-manager.ts  # Evaluation controls
│   ├── test-images-data.ts    # Embedded test images
│   ├── ui-utils.ts            # Selection/UI helpers
│   └── style.css
└── README.md
```

## Detection Pipeline (Implemented)

The detector in `src/main.ts` uses a classical CV-style pipeline built with browser APIs and math only:

1. Convert RGBA image data to grayscale.
2. Compute an adaptive threshold (Otsu-style) and binarize.
3. Extract connected components using 8-neighborhood traversal.
4. Filter non-shape candidates by size, fill ratio, and elongation.
5. Compute geometric descriptors per component:
   - boundary and perimeter estimate
   - convex hull and simplified polygon vertices
   - circularity and solidity
   - oriented fill (PCA-aligned box)
   - radial variance from centroid
6. Classify into one of the 5 shape categories with rule-based confidence scoring.

The detector returns:
- shape list
- confidence per shape
- bounding box
- center point
- area
- processing time

## Evaluation

The app can evaluate predictions against `ground_truth.json`.

Evaluation highlights:
- precision / recall / F1
- IoU-based localization
- center-point and area accuracy
- processing-time scoring

Note: true-negative handling for empty scenes is supported (for example `no_shapes.png`).

## Notes

- No external computer vision libraries are required.
- Test images are bundled in `src/test-images-data.ts` as data URLs.
