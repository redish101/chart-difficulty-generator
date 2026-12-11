/** Parse a Phigros chart JSON into the columnar layout the feature code expects. */

export interface Notes {
  n: number;
  t: number[]; // milliseconds
  type: number[];
  x: number[];
  hold: number[];
  speed: number[];
  floor: number[];
  line: number[];
  side: number[];
}

export interface Chart {
  notes: Notes;
  meta: number[]; // bpm, lines, events, duration, 4 event counts, motion energies, durations
}

const EVENT_KEYS = [
  "judgeLineMoveEvents",
  "judgeLineRotateEvents",
  "speedEvents",
  "judgeLineDisappearEvents",
] as const;

interface RawLine {
  bpm?: number;
  notesAbove?: RawNote[];
  notesBelow?: RawNote[];
  judgeLineMoveEvents?: RawEvent[];
  judgeLineRotateEvents?: RawEvent[];
  speedEvents?: RawEvent[];
  judgeLineDisappearEvents?: RawEvent[];
}

interface RawNote {
  time: number;
  type: number;
  positionX?: number;
  holdTime?: number;
  speed?: number;
  floorPosition?: number;
}

interface RawEvent {
  start?: number;
  end?: number;
  start2?: number;
  end2?: number;
  startTime?: number;
  endTime?: number;
}

export interface RawChart {
  judgeLineList: RawLine[];
}

interface Row {
  t: number;
  type: number;
  x: number;
  hold: number;
  speed: number;
  floor: number;
  line: number;
  side: number;
}

// --- RPE / Phira charts ------------------------------------------------------
// Phira (and Re:PhiEdit) files also carry a "judgeLineList", but notes sit in
// line.notes with [beat, num, den] times against a global BPMList, positions are
// pixels (-540..540) and line events are grouped per eventLayer. convertRpe()
// rewrites them into the official layout so everything below stays unchanged.

interface RpeTime {
  0: number;
  1?: number;
  2?: number;
}

interface RpeNote {
  startTime: number | RpeTime;
  endTime?: number | RpeTime;
  type?: number;
  positionX?: number;
  speed?: number;
  above?: number;
  isFake?: number;
}

interface RpeEvent {
  startTime?: number | RpeTime;
  endTime?: number | RpeTime;
  start?: number;
  end?: number;
}

interface RpeLayer {
  moveXEvents?: RpeEvent[];
  moveYEvents?: RpeEvent[];
  rotateEvents?: RpeEvent[];
  speedEvents?: RpeEvent[];
  alphaEvents?: RpeEvent[];
}

interface RpeLine extends Partial<RawLine> {
  notes?: RpeNote[];
  eventLayers?: RpeLayer[];
}

interface RpeChart {
  BPMList?: { bpm?: number; startTime?: number | RpeTime }[];
  judgeLineList?: RpeLine[];
}

const RPE_PX_PER_UNIT = 60; // 540 px <-> 9 Phigros units

function isRpe(chart: RpeChart & RawChart): boolean {
  if (Array.isArray(chart.BPMList)) return true;
  return (chart.judgeLineList ?? []).some((l) => "notes" in l || "eventLayers" in l);
}

function beats(spec: number | RpeTime | undefined): number {
  if (typeof spec === "number") return spec;
  if (Array.isArray(spec) && spec.length > 0) {
    const den = spec[2];
    return typeof den === "number" && den !== 0 ? spec[0] + (spec[1] ?? 0) / den : spec[0];
  }
  return 0;
}

function beatToMs(bpmList: { bpm?: number; startTime?: number | RpeTime }[]): {
  conv: (beat: number) => number;
  baseBpm: number;
} {
  const segs = bpmList
    .map((e) => [beats(e.startTime), e.bpm ?? 120] as [number, number])
    .sort((a, b) => a[0] - b[0]);
  if (segs.length === 0) segs.push([0, 120]);
  const conv = (beat: number): number => {
    let total = 0;
    for (let i = 0; i < segs.length; i += 1) {
      const [start, bpm] = segs[i];
      const stop = i + 1 < segs.length ? segs[i + 1][0] : Infinity;
      if (beat <= start) break;
      total += (Math.min(beat, stop) - start) * (60000 / bpm);
      if (beat <= stop) break;
    }
    return total;
  };
  return { conv, baseBpm: segs[0][1] };
}

export function convertRpe(chart: RpeChart): RawChart {
  const { conv, baseBpm } = beatToMs(chart.BPMList ?? []);
  const msPerUnit = 60000 / (baseBpm * 32);
  const units = (spec: number | RpeTime | undefined): number => conv(beats(spec)) / msPerUnit;
  const lines: RawLine[] = (chart.judgeLineList ?? []).map((line) => {
    const layers = line.eventLayers ?? [line as RpeLayer];
    const move: RawEvent[] = [];
    const rot: RawEvent[] = [];
    const spd: RawEvent[] = [];
    const disap: RawEvent[] = [];
    for (const layer of layers) {
      for (const e of layer.moveXEvents ?? []) {
        move.push({
          startTime: conv(beats(e.startTime)),
          endTime: conv(beats(e.endTime)),
          start: (e.start ?? 0) / RPE_PX_PER_UNIT,
          end: (e.end ?? 0) / RPE_PX_PER_UNIT,
          start2: 0,
          end2: 0,
        });
      }
      for (const e of layer.moveYEvents ?? []) {
        move.push({
          startTime: conv(beats(e.startTime)),
          endTime: conv(beats(e.endTime)),
          start: 0,
          end: 0,
          start2: (e.start ?? 0) / RPE_PX_PER_UNIT,
          end2: (e.end ?? 0) / RPE_PX_PER_UNIT,
        });
      }
      for (const e of layer.rotateEvents ?? []) {
        rot.push({
          startTime: conv(beats(e.startTime)),
          endTime: conv(beats(e.endTime)),
          start: e.start ?? 0,
          end: e.end ?? 0,
        });
      }
      for (const e of layer.speedEvents ?? []) {
        spd.push({
          startTime: conv(beats(e.startTime)),
          endTime: conv(beats(e.endTime)),
          start: e.start ?? 0,
          end: e.end ?? 0,
        });
      }
      for (const e of layer.alphaEvents ?? []) {
        if ((e.end ?? 255) <= 0.5) {
          disap.push({
            startTime: conv(beats(e.startTime)),
            endTime: conv(beats(e.endTime)),
            start: 0,
            end: 0,
          });
        }
      }
    }
    const above: RawNote[] = [];
    const below: RawNote[] = [];
    for (const n of line.notes ?? []) {
      if (n.isFake) continue;
      const start = units(n.startTime);
      const hold = (n.type ?? 0) === 3 ? Math.max(units(n.endTime) - start, 0) : 0;
      const note: RawNote = {
        time: start,
        type: n.type ?? 1,
        positionX: (n.positionX ?? 0) / RPE_PX_PER_UNIT,
        holdTime: hold,
        speed: n.speed ?? 1,
        floorPosition: 0,
      };
      if ((n.above ?? 1) === 1) above.push(note);
      else below.push(note);
    }
    return {
      bpm: baseBpm,
      notesAbove: above,
      notesBelow: below,
      judgeLineMoveEvents: move,
      judgeLineRotateEvents: rot,
      speedEvents: spd,
      judgeLineDisappearEvents: disap,
    };
  });
  return { judgeLineList: lines };
}

export function parseChart(raw: RawChart & RpeChart): Chart {
  const chart = isRpe(raw) ? convertRpe(raw) : raw;
  const lines = chart.judgeLineList ?? [];
  // Note times are stored in 1/32 of a beat, not milliseconds (event start/endTime
  // are ms). One unit is 60000/(bpm*32) ms; without this a 2.4-minute chart looks
  // like it lasts 10 seconds.
  let bpm = 120;
  if (lines.length > 0) bpm = Math.max(...lines.map((l) => l.bpm ?? 120));
  const msPerUnit = 60000 / (bpm * 32);
  const rows: Row[] = [];
  const evCounts = [0, 0, 0, 0];
  let nEvents = 0;
  let moveEnergy = 0;
  let rotEnergy = 0;
  let rotMax = 0;
  let moveDur = 0;
  let rotDur = 0;

  for (let li = 0; li < lines.length; li += 1) {
    const line = lines[li];
    for (let ei = 0; ei < EVENT_KEYS.length; ei += 1) {
      const evs = line[EVENT_KEYS[ei]] ?? [];
      evCounts[ei] += evs.length;
      nEvents += evs.length;
    }
    for (const ev of line.judgeLineMoveEvents ?? []) {
      const d1 = (ev.end ?? 0) - (ev.start ?? 0);
      const d2 = (ev.end2 ?? 0) - (ev.start2 ?? 0);
      moveEnergy += Math.hypot(d1, d2);
      moveDur += Math.max(0, (ev.endTime ?? 0) - (ev.startTime ?? 0));
    }
    for (const ev of line.judgeLineRotateEvents ?? []) {
      const d = Math.abs((ev.end ?? 0) - (ev.start ?? 0));
      rotEnergy += d;
      rotMax = Math.max(rotMax, d);
      rotDur += Math.max(0, (ev.endTime ?? 0) - (ev.startTime ?? 0));
    }
    const sides: [RawNote[], number][] = [
      [line.notesAbove ?? [], 0],
      [line.notesBelow ?? [], 1],
    ];
    for (const [arr, side] of sides) {
      for (const note of arr) {
        rows.push({
          t: note.time * msPerUnit,
          type: note.type,
          x: note.positionX ?? 0,
          hold: (note.holdTime ?? 0) * msPerUnit,
          speed: note.speed ?? 1,
          floor: note.floorPosition ?? 0,
          line: li,
          side,
        });
      }
    }
  }

  rows.sort((a, b) => a.t - b.t);

  const n = rows.length;
  const notes: Notes = {
    n,
    t: rows.map((r) => r.t),
    type: rows.map((r) => r.type),
    x: rows.map((r) => r.x),
    hold: rows.map((r) => r.hold),
    speed: rows.map((r) => r.speed),
    floor: rows.map((r) => r.floor),
    line: rows.map((r) => r.line),
    side: rows.map((r) => r.side),
  };

  let lastEnd = 0;
  if (n > 0) {
    for (const r of rows) lastEnd = Math.max(lastEnd, r.t + r.hold);
  }
  const duration = lastEnd / 1000;

  const meta = [
    bpm,
    lines.length,
    nEvents,
    duration,
    ...evCounts,
    moveEnergy,
    rotEnergy,
    rotMax,
    rotDur / 1000,
    moveDur / 1000,
  ];
  return { notes, meta };
}
