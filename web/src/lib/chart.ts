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

export function parseChart(chart: RawChart): Chart {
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
