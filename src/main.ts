import "./style.css";
import { SelectionManager } from "./ui-utils.js";
import { EvaluationManager } from "./evaluation-manager.js";

export interface Point {
  x: number;
  y: number;
}

export interface DetectedShape {
  type: "circle" | "triangle" | "rectangle" | "pentagon" | "star";
  confidence: number;
  boundingBox: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  center: Point;
  area: number;
}

export interface DetectionResult {
  shapes: DetectedShape[];
  processingTime: number;
  imageWidth: number;
  imageHeight: number;
}

export class ShapeDetector {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  private static readonly NEIGHBOR_OFFSETS = [
    -1, -1,
    0, -1,
    1, -1,
    -1, 0,
    1, 0,
    -1, 1,
    0, 1,
    1, 1,
  ];

  private static readonly MIN_COMPONENT_AREA = 80;

  private static readonly SHAPE_CATEGORIES: Array<DetectedShape["type"]> = [
    "circle",
    "triangle",
    "rectangle",
    "pentagon",
    "star",
  ];

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
  }

  /**
   * MAIN ALGORITHM TO IMPLEMENT
   * Method for detecting shapes in an image
   * @param imageData - ImageData from canvas
   * @returns Promise<DetectionResult> - Detection results
   *
   * TODO: Implement shape detection algorithm here
   */
  async detectShapes(imageData: ImageData): Promise<DetectionResult> {
    const startTime = performance.now();

    const { width, height } = imageData;
    // Segment foreground (dark shapes) from background using adaptive thresholding.
    const grayscale = this.toGrayscale(imageData.data);
    const threshold = this.estimateThreshold(grayscale);
    const binaryMask = this.createBinaryMask(grayscale, threshold);

    // Group connected foreground pixels into candidate shape components.
    const components = this.extractComponents(binaryMask, width, height);
    const shapes: DetectedShape[] = [];

    for (const component of components) {
      if (!this.isCandidateShape(component)) {
        continue;
      }

      const analysis = this.analyzeComponent(component, binaryMask, width, height);
      if (!analysis) {
        continue;
      }

      shapes.push(analysis);
    }

    shapes.sort((a, b) => {
      if (a.center.y !== b.center.y) {
        return a.center.y - b.center.y;
      }
      return a.center.x - b.center.x;
    });

    const processingTime = performance.now() - startTime;

    return {
      shapes,
      processingTime,
      imageWidth: width,
      imageHeight: height,
    };
  }

  private toGrayscale(data: Uint8ClampedArray): Uint8Array {
    const grayscale = new Uint8Array(data.length / 4);
    for (let i = 0, g = 0; i < data.length; i += 4, g++) {
      const r = data[i] ?? 255;
      const gg = data[i + 1] ?? 255;
      const b = data[i + 2] ?? 255;
      grayscale[g] = Math.round(0.299 * r + 0.587 * gg + 0.114 * b);
    }
    return grayscale;
  }

  private estimateThreshold(grayscale: Uint8Array): number {
    // Build intensity histogram for Otsu threshold search.
    const histogram = new Uint32Array(256);
    for (let i = 0; i < grayscale.length; i++) {
      histogram[grayscale[i] ?? 255]++;
    }

    const totalPixels = grayscale.length;
    let weightedSum = 0;
    for (let i = 0; i < 256; i++) {
      weightedSum += i * (histogram[i] ?? 0);
    }

    let backgroundWeight = 0;
    let backgroundSum = 0;
    let bestThreshold = 127;
    let maxVariance = -1;

    for (let t = 0; t < 256; t++) {
      // Otsu: choose threshold maximizing inter-class variance.
      backgroundWeight += histogram[t] ?? 0;
      if (backgroundWeight === 0) {
        continue;
      }

      const foregroundWeight = totalPixels - backgroundWeight;
      if (foregroundWeight === 0) {
        break;
      }

      backgroundSum += t * (histogram[t] ?? 0);

      const meanBackground = backgroundSum / backgroundWeight;
      const meanForeground = (weightedSum - backgroundSum) / foregroundWeight;
      const varianceBetween =
        backgroundWeight *
        foregroundWeight *
        Math.pow(meanBackground - meanForeground, 2);

      if (varianceBetween > maxVariance) {
        maxVariance = varianceBetween;
        bestThreshold = t;
      }
    }
    // Shapes are pure black in test assets; small positive bias stabilizes noisy images.
    return Math.max(80, Math.min(200, bestThreshold + 40));
  }

  private createBinaryMask(grayscale: Uint8Array, threshold: number): Uint8Array {
    const binaryMask = new Uint8Array(grayscale.length);
    for (let i = 0; i < grayscale.length; i++) {
      binaryMask[i] = (grayscale[i] ?? 255) <= threshold ? 1 : 0;
    }
    return binaryMask;
  }

  private extractComponents(
    mask: Uint8Array,
    width: number,
    height: number
  ): Component[] {
    // Standard flood-fill over binary mask to collect connected foreground blobs.
    const visited = new Uint8Array(mask.length);
    const components: Component[] = [];

    for (let index = 0; index < mask.length; index++) {
      if ((mask[index] ?? 0) === 0 || (visited[index] ?? 0) === 1) {
        continue;
      }

      const queue: number[] = [index];
      visited[index] = 1;

      const pixels: number[] = [];
      let minX = width;
      let minY = height;
      let maxX = 0;
      let maxY = 0;
      let sumX = 0;
      let sumY = 0;

      while (queue.length > 0) {
        const current = queue.pop();
        if (current === undefined) {
          continue;
        }

        pixels.push(current);

        const x = current % width;
        const y = Math.floor(current / width);

        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
        sumX += x;
        sumY += y;

        for (let i = 0; i < ShapeDetector.NEIGHBOR_OFFSETS.length; i += 2) {
          const dx = ShapeDetector.NEIGHBOR_OFFSETS[i] ?? 0;
          const dy = ShapeDetector.NEIGHBOR_OFFSETS[i + 1] ?? 0;
          const nx = x + dx;
          const ny = y + dy;

          if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
            continue;
          }

          const nextIndex = ny * width + nx;
          if ((mask[nextIndex] ?? 0) === 1 && (visited[nextIndex] ?? 0) === 0) {
            visited[nextIndex] = 1;
            queue.push(nextIndex);
          }
        }
      }

      // Aggregate pixel moments into component metadata used by later classifiers.
      const area = pixels.length;
      const component: Component = {
        pixels,
        area,
        minX,
        minY,
        maxX,
        maxY,
        centerX: sumX / area,
        centerY: sumY / area,
      };

      components.push(component);
    }

    return components;
  }

  private isCandidateShape(component: Component): boolean {
    // Quick reject rules remove tiny blobs and line-like noise before expensive geometry.
    if (component.area < ShapeDetector.MIN_COMPONENT_AREA) {
      return false;
    }

    const width = component.maxX - component.minX + 1;
    const height = component.maxY - component.minY + 1;
    if (width < 8 || height < 8) {
      return false;
    }

    const bboxArea = width * height;
    const fillRatio = component.area / Math.max(1, bboxArea);
    if (fillRatio < 0.18) {
      return false;
    }

    const elongation = Math.max(width, height) / Math.max(1, Math.min(width, height));
    if (elongation > 6) {
      return false;
    }

    return true;
  }

  private analyzeComponent(
    component: Component,
    mask: Uint8Array,
    width: number,
    height: number
  ): DetectedShape | null {
    // Boundary geometry drives most of the classification metrics.
    const boundaryPoints = this.extractBoundaryPoints(component, mask, width, height);
    if (boundaryPoints.length < 8) {
      return null;
    }

    const perimeterEdges = this.calculatePerimeterEdges(component, mask, width, height);
    if (perimeterEdges <= 0) {
      return null;
    }

    // Circularity close to 1 indicates a circle-like contour.
    const circularity =
      (4 * Math.PI * component.area) / Math.max(1, perimeterEdges * perimeterEdges);

    // Convex hull + simplified polygon gives an approximate vertex count.
    const hull = this.computeConvexHull(boundaryPoints);
    if (hull.length < 3) {
      return null;
    }

    const hullArea = this.polygonArea(hull);
    const hullPerimeter = this.polygonPerimeter(hull);
    const simplifiedHull = this.simplifyPolygon(
      hull,
      Math.max(1.2, hullPerimeter * 0.01)
    );

    const solidity = component.area / Math.max(1, hullArea);
    const bboxWidth = component.maxX - component.minX + 1;
    const bboxHeight = component.maxY - component.minY + 1;
    const bboxAspect = Math.max(bboxWidth, bboxHeight) / Math.max(1, Math.min(bboxWidth, bboxHeight));
    const axisAlignedFill = component.area / Math.max(1, bboxWidth * bboxHeight);

    const { orientedFill, radialCoefficient } = this.computeShapeDescriptors(
      component,
      boundaryPoints,
      width
    );

    const vertexCount = Math.max(3, simplifiedHull.length);
    const { type, confidence } = this.classifyShape({
      circularity,
      solidity,
      vertexCount,
      orientedFill,
      radialCoefficient,
      bboxAspect,
      axisAlignedFill,
    });

    return {
      type,
      confidence,
      boundingBox: {
        x: component.minX,
        y: component.minY,
        width: bboxWidth,
        height: bboxHeight,
      },
      center: {
        x: component.centerX,
        y: component.centerY,
      },
      area: component.area,
    };
  }

  private extractBoundaryPoints(
    component: Component,
    mask: Uint8Array,
    width: number,
    height: number
  ): Point[] {
    // A boundary pixel has at least one neighboring background pixel (or image edge).
    const boundary: Point[] = [];

    for (const pixel of component.pixels) {
      const x = pixel % width;
      const y = Math.floor(pixel / width);

      let isBoundary = false;
      for (let i = 0; i < ShapeDetector.NEIGHBOR_OFFSETS.length; i += 2) {
        const dx = ShapeDetector.NEIGHBOR_OFFSETS[i] ?? 0;
        const dy = ShapeDetector.NEIGHBOR_OFFSETS[i + 1] ?? 0;
        const nx = x + dx;
        const ny = y + dy;

        if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
          isBoundary = true;
          break;
        }

        if ((mask[ny * width + nx] ?? 0) === 0) {
          isBoundary = true;
          break;
        }
      }

      if (isBoundary) {
        boundary.push({ x, y });
      }
    }

    return boundary;
  }

  private calculatePerimeterEdges(
    component: Component,
    mask: Uint8Array,
    width: number,
    height: number
  ): number {
    // Perimeter proxy: count exposed 4-neighborhood edges around filled pixels.
    let edges = 0;

    for (const pixel of component.pixels) {
      const x = pixel % width;
      const y = Math.floor(pixel / width);

      if (x === 0 || (mask[y * width + (x - 1)] ?? 0) === 0) edges++;
      if (x === width - 1 || (mask[y * width + (x + 1)] ?? 0) === 0) edges++;
      if (y === 0 || (mask[(y - 1) * width + x] ?? 0) === 0) edges++;
      if (y === height - 1 || (mask[(y + 1) * width + x] ?? 0) === 0) edges++;
    }

    return edges;
  }

  private computeShapeDescriptors(
    component: Component,
    boundaryPoints: Point[],
    imageWidth: number
  ): {
    orientedFill: number;
    radialCoefficient: number;
  } {
    const centerX = component.centerX;
    const centerY = component.centerY;

    let sumXX = 0;
    let sumYY = 0;
    let sumXY = 0;

    // Derive principal axes (PCA) to make fill metrics less sensitive to rotation.
    for (const pixel of component.pixels) {
      const x = pixel % imageWidth;
      const y = Math.floor(pixel / imageWidth);
      const dx = x - centerX;
      const dy = y - centerY;
      sumXX += dx * dx;
      sumYY += dy * dy;
      sumXY += dx * dy;
    }

    const invN = 1 / Math.max(1, component.pixels.length);
    const covXX = sumXX * invN;
    const covYY = sumYY * invN;
    const covXY = sumXY * invN;

    // Closed-form eigen decomposition for 2x2 covariance matrix.
    const trace = covXX + covYY;
    const determinant = covXX * covYY - covXY * covXY;
    const discriminant = Math.max(0, trace * trace * 0.25 - determinant);
    const lambda = trace * 0.5 + Math.sqrt(discriminant);

    let axisX = lambda - covYY;
    let axisY = covXY;
    const axisLength = Math.hypot(axisX, axisY);
    if (axisLength < 1e-6) {
      axisX = 1;
      axisY = 0;
    } else {
      axisX /= axisLength;
      axisY /= axisLength;
    }

    const orthoX = -axisY;
    const orthoY = axisX;

    let minA = Number.POSITIVE_INFINITY;
    let maxA = Number.NEGATIVE_INFINITY;
    let minB = Number.POSITIVE_INFINITY;
    let maxB = Number.NEGATIVE_INFINITY;

    for (const pixel of component.pixels) {
      const x = pixel % imageWidth;
      const y = Math.floor(pixel / imageWidth);
      const dx = x - centerX;
      const dy = y - centerY;
      const projA = dx * axisX + dy * axisY;
      const projB = dx * orthoX + dy * orthoY;

      minA = Math.min(minA, projA);
      maxA = Math.max(maxA, projA);
      minB = Math.min(minB, projB);
      maxB = Math.max(maxB, projB);
    }

    const orientedWidth = maxA - minA + 1;
    const orientedHeight = maxB - minB + 1;
    const orientedFill = component.area / Math.max(1, orientedWidth * orientedHeight);

    let radialMean = 0;
    const radialDistances: number[] = [];
    for (const p of boundaryPoints) {
      const dist = Math.hypot(p.x - centerX, p.y - centerY);
      radialDistances.push(dist);
      radialMean += dist;
    }
    radialMean /= Math.max(1, radialDistances.length);

    let radialVariance = 0;
    for (const dist of radialDistances) {
      const delta = dist - radialMean;
      radialVariance += delta * delta;
    }

    radialVariance /= Math.max(1, radialDistances.length);
    const radialStdDev = Math.sqrt(radialVariance);
    const radialCoefficient = radialStdDev / Math.max(1e-6, radialMean);

    return {
      orientedFill,
      radialCoefficient,
    };
  }

  private classifyShape(features: {
    circularity: number;
    solidity: number;
    vertexCount: number;
    orientedFill: number;
    radialCoefficient: number;
    bboxAspect: number;
    axisAlignedFill: number;
  }): {
    type: DetectedShape["type"];
    confidence: number;
  } {
    const {
      circularity,
      solidity,
      vertexCount,
      orientedFill,
      radialCoefficient,
      bboxAspect,
      axisAlignedFill,
    } = features;

    let type: DetectedShape["type"];
    let confidence = 0.65;

    // Stars tend to have low solidity (concave) and high radial variation.
    if (solidity < 0.8 && radialCoefficient > 0.2) {
      type = "star";
      confidence =
        0.65 +
        Math.min(0.3, (0.8 - solidity) * 0.8) +
        Math.min(0.2, (radialCoefficient - 0.2) * 1.5);
    // Circles have stable radius around center and medium bbox fill (~pi/4).
    } else if (
      bboxAspect < 1.25 &&
      axisAlignedFill > 0.68 &&
      axisAlignedFill < 0.88 &&
      radialCoefficient < 0.15 &&
      (circularity > 0.7 || vertexCount >= 7)
    ) {
      type = "circle";
      confidence =
        0.72 +
        Math.min(0.18, Math.max(0, (circularity - 0.7) * 0.9)) +
        Math.min(0.09, Math.max(0, (0.15 - radialCoefficient) * 1.8));
    } else if (vertexCount <= 3) {
      type = "triangle";
      const vertexScore = 1 - Math.min(1, Math.abs(vertexCount - 3));
      const fillScore = 1 - Math.min(1, Math.abs(orientedFill - 0.5) * 2);
      confidence = 0.55 + 0.25 * vertexScore + 0.2 * fillScore;
    // Rectangles are highly filled in oriented boxes and less radially uniform than circles.
    } else if (
      vertexCount <= 4 ||
      (orientedFill > 0.82 && axisAlignedFill > 0.72 && radialCoefficient >= 0.15)
    ) {
      type = "rectangle";
      const vertexScore = 1 - Math.min(1, Math.abs(vertexCount - 4) * 0.5);
      const fillScore = Math.min(1, Math.max(0, (orientedFill - 0.72) / 0.28));
      confidence = 0.6 + 0.2 * vertexScore + 0.2 * fillScore;
    } else if (vertexCount <= 6) {
      type = "pentagon";
      const vertexScore = 1 - Math.min(1, Math.abs(vertexCount - 5) * 0.5);
      const fillScore = 1 - Math.min(1, Math.abs(orientedFill - 0.67) * 2);
      confidence = 0.58 + 0.22 * vertexScore + 0.2 * fillScore;
    } else {
      if (circularity > 0.74) {
        type = "circle";
        confidence = 0.6 + Math.min(0.3, (circularity - 0.74));
      } else {
        type = "pentagon";
        confidence = 0.55;
      }
    }

    if (!ShapeDetector.SHAPE_CATEGORIES.includes(type)) {
      type = "rectangle";
    }

    confidence = Math.max(0.5, Math.min(0.99, confidence));

    return { type, confidence };
  }

  private computeConvexHull(points: Point[]): Point[] {
    if (points.length <= 3) {
      return [...points];
    }

    // Monotonic chain hull: O(n log n), robust for unordered boundary samples.
    const sorted = [...points].sort((a, b) => {
      if (a.x !== b.x) {
        return a.x - b.x;
      }
      return a.y - b.y;
    });

    const lower: Point[] = [];
    for (const point of sorted) {
      while (lower.length >= 2) {
        const q = lower[lower.length - 1];
        const p = lower[lower.length - 2];
        if (!p || !q || this.cross(p, q, point) > 0) {
          break;
        }
        lower.pop();
      }
      lower.push(point);
    }

    const upper: Point[] = [];
    for (let i = sorted.length - 1; i >= 0; i--) {
      const point = sorted[i]!;
      while (upper.length >= 2) {
        const q = upper[upper.length - 1];
        const p = upper[upper.length - 2];
        if (!p || !q || this.cross(p, q, point) > 0) {
          break;
        }
        upper.pop();
      }
      upper.push(point);
    }

    lower.pop();
    upper.pop();

    return [...lower, ...upper];
  }

  private simplifyPolygon(points: Point[], epsilon: number): Point[] {
    if (points.length <= 3) {
      return [...points];
    }

    // Run RDP on a closed polyline and then drop duplicated terminal point.
    const closed = [...points, points[0]!];
    const simplifiedClosed = this.rdp(closed, epsilon);

    if (simplifiedClosed.length > 1) {
      simplifiedClosed.pop();
    }

    return simplifiedClosed.length >= 3 ? simplifiedClosed : [...points];
  }

  private rdp(points: Point[], epsilon: number): Point[] {
    if (points.length <= 2) {
      return [...points];
    }

    const start = points[0]!;
    const end = points[points.length - 1]!;

    let maxDistance = -1;
    let farthestIndex = -1;

    for (let i = 1; i < points.length - 1; i++) {
      const distance = this.pointLineDistance(points[i]!, start, end);
      if (distance > maxDistance) {
        maxDistance = distance;
        farthestIndex = i;
      }
    }

    // Recursive split at farthest point until all segments satisfy epsilon.
    if (maxDistance > epsilon && farthestIndex > 0) {
      const left = this.rdp(points.slice(0, farthestIndex + 1), epsilon);
      const right = this.rdp(points.slice(farthestIndex), epsilon);
      left.pop();
      return [...left, ...right];
    }

    return [start, end];
  }

  private pointLineDistance(point: Point, start: Point, end: Point): number {
    const dx = end.x - start.x;
    const dy = end.y - start.y;

    if (dx === 0 && dy === 0) {
      return Math.hypot(point.x - start.x, point.y - start.y);
    }

    const numerator =
      Math.abs(dy * point.x - dx * point.y + end.x * start.y - end.y * start.x);
    return numerator / Math.hypot(dx, dy);
  }

  private polygonArea(points: Point[]): number {
    if (points.length < 3) {
      return 0;
    }

    let area = 0;
    for (let i = 0; i < points.length; i++) {
      const current = points[i]!;
      const next = points[(i + 1) % points.length]!;
      area += current.x * next.y - next.x * current.y;
    }

    return Math.abs(area) * 0.5;
  }

  private polygonPerimeter(points: Point[]): number {
    if (points.length < 2) {
      return 0;
    }

    let perimeter = 0;
    for (let i = 0; i < points.length; i++) {
      const current = points[i]!;
      const next = points[(i + 1) % points.length]!;
      perimeter += Math.hypot(next.x - current.x, next.y - current.y);
    }
    return perimeter;
  }

  private cross(o: Point, a: Point, b: Point): number {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  }

  loadImage(file: File): Promise<ImageData> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        this.canvas.width = img.width;
        this.canvas.height = img.height;
        this.ctx.drawImage(img, 0, 0);
        const imageData = this.ctx.getImageData(0, 0, img.width, img.height);
        resolve(imageData);
      };
      img.onerror = reject;
      img.src = URL.createObjectURL(file);
    });
  }
}

interface Component {
  pixels: number[];
  area: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  centerX: number;
  centerY: number;
}

class ShapeDetectionApp {
  private detector: ShapeDetector;
  private imageInput: HTMLInputElement;
  private resultsDiv: HTMLDivElement;
  private testImagesDiv: HTMLDivElement;
  private evaluateButton: HTMLButtonElement;
  private evaluationResultsDiv: HTMLDivElement;
  private selectionManager: SelectionManager;
  private evaluationManager: EvaluationManager;

  constructor() {
    const canvas = document.getElementById(
      "originalCanvas"
    ) as HTMLCanvasElement;
    this.detector = new ShapeDetector(canvas);

    this.imageInput = document.getElementById("imageInput") as HTMLInputElement;
    this.resultsDiv = document.getElementById("results") as HTMLDivElement;
    this.testImagesDiv = document.getElementById(
      "testImages"
    ) as HTMLDivElement;
    this.evaluateButton = document.getElementById(
      "evaluateButton"
    ) as HTMLButtonElement;
    this.evaluationResultsDiv = document.getElementById(
      "evaluationResults"
    ) as HTMLDivElement;

    this.selectionManager = new SelectionManager();
    this.evaluationManager = new EvaluationManager(
      this.detector,
      this.evaluateButton,
      this.evaluationResultsDiv
    );

    this.setupEventListeners();
    this.loadTestImages().catch(console.error);
  }

  private setupEventListeners(): void {
    this.imageInput.addEventListener("change", async (event) => {
      const file = (event.target as HTMLInputElement).files?.[0];
      if (file) {
        await this.processImage(file);
      }
    });

    this.evaluateButton.addEventListener("click", async () => {
      const selectedImages = this.selectionManager.getSelectedImages();
      await this.evaluationManager.runSelectedEvaluation(selectedImages);
    });
  }

  private async processImage(file: File): Promise<void> {
    try {
      this.resultsDiv.innerHTML = "<p>Processing...</p>";

      const imageData = await this.detector.loadImage(file);
      const results = await this.detector.detectShapes(imageData);

      this.displayResults(results);
    } catch (error) {
      this.resultsDiv.innerHTML = `<p>Error: ${error}</p>`;
    }
  }

  private displayResults(results: DetectionResult): void {
    const { shapes, processingTime } = results;

    let html = `
      <p><strong>Processing Time:</strong> ${processingTime.toFixed(2)}ms</p>
      <p><strong>Shapes Found:</strong> ${shapes.length}</p>
    `;

    if (shapes.length > 0) {
      html += "<h4>Detected Shapes:</h4><ul>";
      shapes.forEach((shape) => {
        html += `
          <li>
            <strong>${
              shape.type.charAt(0).toUpperCase() + shape.type.slice(1)
            }</strong><br>
            Confidence: ${(shape.confidence * 100).toFixed(1)}%<br>
            Center: (${shape.center.x.toFixed(1)}, ${shape.center.y.toFixed(
          1
        )})<br>
            Area: ${shape.area.toFixed(1)}px²
          </li>
        `;
      });
      html += "</ul>";
    } else {
      html +=
        "<p>No shapes detected. Please implement the detection algorithm.</p>";
    }

    this.resultsDiv.innerHTML = html;
  }

  private async loadTestImages(): Promise<void> {
    try {
      const module = await import("./test-images-data.js");
      const testImages = module.testImages;
      const imageNames = module.getAllTestImageNames();

      let html =
        '<h4>Click to upload your own image or use test images for detection. Right-click test images to select/deselect for evaluation:</h4><div class="evaluation-controls"><button id="selectAllBtn">Select All</button><button id="deselectAllBtn">Deselect All</button><span class="selection-info">0 images selected</span></div><div class="test-images-grid">';

      // Add upload functionality as first grid item
      html += `
        <div class="test-image-item upload-item" onclick="triggerFileUpload()">
          <div class="upload-icon">📁</div>
          <div class="upload-text">Upload Image</div>
          <div class="upload-subtext">Click to select file</div>
        </div>
      `;

      imageNames.forEach((imageName) => {
        const dataUrl = testImages[imageName as keyof typeof testImages];
        const displayName = imageName
          .replace(/[_-]/g, " ")
          .replace(/\.(svg|png)$/i, "");
        html += `
          <div class="test-image-item" data-image="${imageName}" 
               onclick="loadTestImage('${imageName}', '${dataUrl}')" 
               oncontextmenu="toggleImageSelection(event, '${imageName}')">
            <img src="${dataUrl}" alt="${imageName}">
            <div>${displayName}</div>
          </div>
        `;
      });

      html += "</div>";
      this.testImagesDiv.innerHTML = html;

      this.selectionManager.setupSelectionControls();

      (window as any).loadTestImage = async (name: string, dataUrl: string) => {
        try {
          const response = await fetch(dataUrl);
          const blob = await response.blob();
          const file = new File([blob], name, { type: "image/svg+xml" });

          const imageData = await this.detector.loadImage(file);
          const results = await this.detector.detectShapes(imageData);
          this.displayResults(results);

          console.log(`Loaded test image: ${name}`);
        } catch (error) {
          console.error("Error loading test image:", error);
        }
      };

      (window as any).toggleImageSelection = (
        event: MouseEvent,
        imageName: string
      ) => {
        event.preventDefault();
        this.selectionManager.toggleImageSelection(imageName);
      };

      // Add upload functionality
      (window as any).triggerFileUpload = () => {
        this.imageInput.click();
      };
    } catch (error) {
      this.testImagesDiv.innerHTML = `
        <p>Test images not available. Run 'node convert-svg-to-png.js' to generate test image data.</p>
        <p>SVG files are available in the test-images/ directory.</p>
      `;
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new ShapeDetectionApp();
});
