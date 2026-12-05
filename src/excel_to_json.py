"""Convert the first worksheet of each Excel workbook to pipeline input JSON."""

import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def configured_path(name: str, default: str) -> Path:
    value = os.getenv(name, default).strip()
    if not value or value == "your_path":
        raise ValueError(f"Configure {name} no arquivo .env com uma pasta válida.")
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def convert_folder(input_folder: Path, output_folder: Path) -> int:
    if not input_folder.is_dir():
        raise ValueError(f"Pasta de entrada não encontrada: {input_folder}")

    workbooks = sorted(
        path for path in input_folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".xlsx"
        and not path.name.startswith("~$")
    )
    if not workbooks:
        print(f"Nenhum arquivo .xlsx encontrado em {input_folder}.")
        return 0

    output_folder.mkdir(parents=True, exist_ok=True)
    for workbook in workbooks:
        # Text identifiers retain zeros; numeric Excel display masks are not retained.
        frame = pd.read_excel(workbook, dtype=str, keep_default_na=False)
        frame = frame.replace(r"^\s*$", "NA", regex=True).fillna("NA")
        destination = output_folder / f"{workbook.stem}.json"
        with destination.open("w", encoding="utf-8") as output:
            json.dump({"rows": frame.to_dict(orient="records")}, output,
                      ensure_ascii=False, indent=2)
            output.write("\n")
        print(f"Convertido: {workbook.name} -> {destination}")
    return len(workbooks)


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    input_folder = configured_path("EXCEL_INPUT_FOLDER", "data")
    output_folder = configured_path("JSON_OUTPUT_FOLDER", "outputs/converted")
    count = convert_folder(input_folder, output_folder)
    print(f"Concluído. {count} arquivo(s) convertido(s).")


if __name__ == "__main__":
    main()
