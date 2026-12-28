#!/usr/bin/env python3
"""Optional CPU-only readers. No model repository Python, network calls, or exported user data.

Uses pretrained ONNX artifacts verified before loading. RapidOCR's bundled recognizer is not a
Cyrillic specialist. Its score on Russian is a comparison, not a fallback selected implicitly.
"""
import argparse
import hashlib
from pathlib import Path
import time

import client
from receipts import write_receipt

ENCODER = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
PINS = {'onnx/model_qint8_arm64.onnx':'783fea82d71a58179b830a4dbd2d58447e640609e98eedf9ffa12622d375a672',
        'tokenizer.json':'2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8'}
OCR_PINS = {'ch_PP-OCRv4_det_infer.onnx':'d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9',
            'ch_PP-OCRv4_rec_infer.onnx':'48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b',
            'ch_ppocr_mobile_v2.0_cls_infer.onnx':'e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c'}


def check_files(directory, pins):
    for name, digest in pins.items():
        try:
            with (directory / name).open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                    raise client.ApiError(f'unexpected digest for {name}')
        except OSError:
            raise client.ApiError(f'missing local model asset {name}') from None


class Embedder:
    """Mean pool unpadded MiniLM outputs. Stream fixed-size batches, even for a large repository."""
    def __init__(self, directory):
        root = Path(directory)
        check_files(root, PINS)
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError:
            raise client.ApiError('semantic retrieval needs onnxruntime, numpy and tokenizers') from None
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 3
        settings.inter_op_num_threads = 1
        self.engine = ort.InferenceSession(str(root/'onnx/model_qint8_arm64.onnx'), sess_options=settings,
                                           providers=['CPUExecutionProvider'])
        self.tokenizer = Tokenizer.from_file(str(root/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=1, pad_token='<pad>')

    def __call__(self, texts):
        import numpy as np
        out = []
        for i in range(0, len(texts), 16):
            encoded = self.tokenizer.encode_batch(texts[i:i+16])
            ids = np.array([x.ids for x in encoded], dtype=np.int64)
            mask = np.array([x.attention_mask for x in encoded], dtype=np.int64)
            hidden, = self.engine.run(None, {'input_ids':ids, 'token_type_ids':np.zeros_like(ids), 'attention_mask':mask})
            vectors = np.einsum('ijk,ij->ik', hidden, mask.astype(np.float32))
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            out.extend(vectors.tolist())
        return out


def join_boxes(boxes):
    cells = []
    for corners, text, _ in boxes:
        x, y = zip(*corners)
        cells.append(((min(y)+max(y))/2, min(x), max(y)-min(y), text))
    lines = []
    for y, x, h, text in sorted(cells):
        if not lines or y - lines[-1][0] > .5*min(h, lines[-1][1]):
            lines.append((y, h, []))
        lines[-1][-1].append((x,text))
    return '\n'.join(' '.join(t for _,t in sorted(line)) for _,_,line in lines)


class RapidReader:
    def __init__(self):
        try:
            import rapidocr_onnxruntime as rapid
        except ImportError:
            raise client.ApiError('install the optional rapidocr-onnxruntime==1.4.4 package') from None
        check_files(Path(rapid.__file__).parent/'models', OCR_PINS)
        self.engine = rapid.RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1)

    def __call__(self, png):
        import ocr_lab
        boxes, _ = self.engine(ocr_lab.png_of(ocr_lab.load_image(png)))
        return join_boxes(boxes or [])


def main(argv=None):
    import ocr_lab as ocr
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--image', type=Path)
    p.add_argument('--transcript', type=Path)
    a = p.parse_args(argv)
    if bool(a.image) != bool(a.transcript) or a.receipt.resolve() in [x.resolve() for x in (a.image,a.transcript) if x]:
        p.error('supply both image and transcript or neither, and a distinct output')
    start = time.monotonic()
    reader = RapidReader()
    doc = {'schema':'local-ocr-v1', 'models':OCR_PINS, 'init_s':time.monotonic()-start, 'rows':[]}
    inputs = [('external', *ocr.external(a.image, a.transcript))] if a.image else [
        (title,png,lines) for title,_,_,(_,png),lines in ocr.build()]
    for title,png,lines in inputs:
        start = time.monotonic()
        result = reader(png)
        score = ocr.scored(result, ocr.reference_of(lines))
        doc['rows'].append(dict(score,id=title,image_sha256=ocr.sha(png),elapsed_s=time.monotonic()-start))
        print(title, score['exact'], score['cer'])
    write_receipt(a.receipt, doc)
    return client.PASS if all(x['exact'] for x in doc['rows']) else client.FAIL


if __name__ == '__main__':
    client.run(main)
