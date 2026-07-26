import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const buildDir = "F:/Current_Project/Paper-Making-Grade-Change Intelligence/ppt_build";
const input = `${buildDir}/template-starter.pptx`;
const output = "F:/Current_Project/Paper-Making-Grade-Change Intelligence/Grade_Change_Intelligence_Rudransh_Vatsa.pptx";

const deck = await PresentationFile.importPptx(await FileBlob.load(input));

const snapshot = await deck.inspect({ kind: "textbox,notes", maxChars: 30000 });
const records = snapshot.ndjson.trim().split("\n").map((line) => JSON.parse(line));
const element = (slide, name) => {
  const record = records.find((item) => item.kind === "textbox" && item.slide === slide && item.name === name);
  if (!record) throw new Error(`Missing ${name} on slide ${slide}`);
  return deck.resolve(record.id);
};
const note = (slide) => {
  const record = records.find((item) => item.kind === "notes" && item.slide === slide);
  if (!record) throw new Error(`Missing notes for slide ${slide}`);
  return deck.resolve(record.id);
};
const put = (slide, name, value) => { element(slide, name).text = value; };

put(1, "Subtitle 3", "\nGRADE CHANGE INTELLIGENCE");
put(1, "TextBox 6", "PS ID – Not provided\nTitle – Grade Change Intelligence\nTheme – Industrial AI\nCategory – Software\nStudent – Rudransh Vatsa\nStudent ID – __________");

put(2, "Title 1", "GRADE CHANGE INTELLIGENCE");
put(2, "TextBox 8", "Proposed Solution\n• AI intelligence layer for paper-machine grade transitions\n• Predicts Basis Weight off-spec risk before the ±2.5% quality limit\n• Explains risk with SHAP and recommends recipe-safe setpoints\n• Uses similar historical transitions and operator feedback\n\nNovelty: one operator view combines prediction, no-action forecast and stabilization intelligence.");

put(3, "Title 1", "TECHNICAL APPROACH");
put(3, "TextBox 8", "Python • Streamlit • XGBoost • SHAP • Plotly\n\nSynthetic telemetry → Feature engineering → 5-minute risk prediction\n→ SHAP root cause → Recipe-safe action → Operator feedback\n\nParallel intelligence: correlation discovery • historical similarity • stabilization analysis");

put(4, "Title 1", "FEASIBILITY AND VIABILITY");
put(4, "TextBox 8", "Feasible now\n• 300 physics-inspired transitions: 151 success / 149 failure\n• F1: 98.3% | AUC: 99.8% on synthetic test data\n\nRisks and controls\n• Synthetic data → validate with QCS historian data\n• Safe actions → recipe limits + human approval\n• Model drift → feedback log supports future retraining");

put(5, "Title 1", "ARTIFACTS");
put(5, "TextBox 8", "Live prototype\n• Live Monitor: risk gauge, BW forecast and SHAP explanation\n• Correlations: novel links, Granger signals and stabilization view\n• Recommendations: historical matching, recipe validation, accept/reject log\n\nSubmission evidence\n• Source code • trained model artifacts • README • dashboard workflow");

put(6, "Title 1", "RESEARCH AND REFERENCES");
put(6, "TextBox 8", "• Honeywell IDEA: Grade Change Intelligence in Paper Making Process\n• QCS context: coordinated MD ramps and quality stabilization\n• Evidence: physics-inspired synthetic telemetry; no real mill data used\n• Deployment: connect QCS historian / OPC-UA data and validate before use");

for (let slide = 1; slide <= 6; slide += 1) {
  put(slide, `Footer Placeholder ${slide === 1 ? 3 : 6}`, "@SIH Idea submission- Template");
  put(slide, `Slide Number Placeholder ${slide === 1 ? 4 : 5}`, String(slide));
}

const notes = [
  "[Sources]\n- User-provided Honeywell IDEA template and problem statement.\n- Student metadata supplied by user.",
  "[Sources]\n- User-provided problem statement.\n- Project README.md and implemented Streamlit application.",
  "[Sources]\n- Project repository: setup_and_train.py, engines/, data/, pages/.\n- No external assets used.",
  "[Sources]\n- Project models/metrics.json and data/generated/metadata.parquet.\n- All performance claims are synthetic-data results.",
  "[Sources]\n- Project Streamlit pages and repository artifacts.\n- No external assets used.",
  "[Sources]\n- User-provided Honeywell problem statement and project README.md.\n- No external research claims used."
];

for (let i = 0; i < notes.length; i += 1) {
  note(i + 1).setText(notes[i]);
}

const pptx = await PresentationFile.exportPptx(deck);
await pptx.save(output);
console.log(`Saved ${output}`);
