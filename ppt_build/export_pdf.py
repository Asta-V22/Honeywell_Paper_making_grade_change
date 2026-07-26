from pathlib import Path
from PIL import Image

root = Path(r"F:\Current_Project\Paper-Making-Grade-Change Intelligence")
slides_dir = root / "Grade_Change_Intelligence_Rudransh_Vatsa"
output = root / "Grade_Change_Intelligence_Rudransh_Vatsa.pdf"

slide_paths = sorted(
    slides_dir.glob("slide-*.png"), key=lambda path: int(path.stem.split("-")[-1])
)
if len(slide_paths) != 6:
    raise RuntimeError(f"Expected 6 rendered slides, found {len(slide_paths)}")

images = [Image.open(path).convert("RGB") for path in slide_paths]
try:
    images[0].save(output, "PDF", save_all=True, append_images=images[1:], resolution=150.0)
finally:
    for image in images:
        image.close()

print(output)
