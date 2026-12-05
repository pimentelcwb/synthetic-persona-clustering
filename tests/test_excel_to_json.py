"""Exercise conversion with real workbooks in temporary folders."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import excel_to_json as converter


class ExcelConversionTests(unittest.TestCase):
    def test_main_loads_dotenv_and_converts_workbook(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'incoming'
            source.mkdir()
            with pd.ExcelWriter(source / 'questionnaire.xlsx') as writer:
                pd.DataFrame([
                    {'id': '001', 'cidade': 'São Paulo', 'resposta': '   '},
                    {'id': '002', 'cidade': None, 'resposta': 'NULL'},
                ]).to_excel(writer, index=False, sheet_name='Respostas')
                pd.DataFrame([{'other': 'ignored'}]).to_excel(
                    writer, index=False, sheet_name='Outra aba')
            (source / '~$questionnaire.xlsx').write_text('temporary lock file')
            (source / 'notes.txt').write_text('ignored')
            (root / '.env').write_text(
                'EXCEL_INPUT_FOLDER=incoming\nJSON_OUTPUT_FOLDER=unused\n')
            with patch.object(converter, 'PROJECT_ROOT', root), patch.dict(
                os.environ, {'JSON_OUTPUT_FOLDER': 'nested/converted'}, clear=True
            ):
                converter.main()
            output = root / 'nested/converted/questionnaire.json'
            self.assertEqual(json.loads(output.read_text()), {'rows': [
                {'id': '001', 'cidade': 'São Paulo', 'resposta': 'NA'},
                {'id': '002', 'cidade': 'NA', 'resposta': 'NULL'},
            ]})
            self.assertEqual(len(list(output.parent.iterdir())), 1)
            self.assertFalse((root / 'unused').exists())

    def test_missing_and_empty_input_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'output'
            with self.assertRaisesRegex(ValueError, 'Pasta de entrada'):
                converter.convert_folder(root / 'missing', output)
            self.assertEqual(converter.convert_folder(root, output), 0)
            self.assertFalse(output.exists())

    def test_placeholder_and_blank_configuration(self):
        for value in ('your_path', '', '   '):
            with self.subTest(value=value), patch.dict(
                os.environ, {'EXCEL_INPUT_FOLDER': value}
            ):
                with self.assertRaisesRegex(ValueError, 'EXCEL_INPUT_FOLDER'):
                    converter.configured_path('EXCEL_INPUT_FOLDER', 'data')


if __name__ == '__main__':
    unittest.main()
