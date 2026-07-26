import fs from "node:fs/promises";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const source = "F:/Current_Project/Paper-Making-Grade-Change Intelligence/ppt_build/template_source.pptx";
const presentation = await PresentationFile.importPptx(await FileBlob.load(source));
const snapshot = await presentation.inspect({
  kind: "slide,textbox,shape,image,table,chart,notes,layout",
  include: "id,slide,name,title,text,textPreview,bbox,isPlaceholder,placeholders",
  maxChars: 30000,
});
await fs.mkdir("F:/Current_Project/Paper-Making-Grade-Change Intelligence/ppt_build/template-inspect", { recursive: true });
await fs.writeFile(
  "F:/Current_Project/Paper-Making-Grade-Change Intelligence/ppt_build/template-inspect/template-inspect.ndjson",
  snapshot.ndjson,
  "utf8",
);
console.log("Template inspection saved.");
