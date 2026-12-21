"""Audit NEU-DET and GC10-DET mirrors (Kaggle) and write outputs/cross_dataset/data_audit.json.

usage: python src/cross_audit.py <neu_root> <gc10_root> [out_json]
neu_root = .../NEU-DET (has train/ and validation/), gc10_root = folder with 1..10 and lable/.
"""
import collections
import json
import os
import sys
import xml.etree.ElementTree as ET

from PIL import Image


def parse(xml):
    r = ET.parse(xml).getroot()
    objs = [o.findtext("name") for o in r.findall("object")]
    return r.findtext("filename"), objs


def main(neu, gc, out):
    res = {"neu": {}, "gc10": {}}
    # NEU-DET
    n_img = collections.Counter()
    n_box = collections.Counter()
    sizes = collections.Counter()
    for sp in ("train", "validation"):
        for cls in os.listdir(f"{neu}/{sp}/images"):
            for f in os.listdir(f"{neu}/{sp}/images/{cls}"):
                n_img[cls] += 1
                with Image.open(f"{neu}/{sp}/images/{cls}/{f}") as im:
                    sizes[f"{im.size[0]}x{im.size[1]} {im.mode}"] += 1
        for x in os.listdir(f"{neu}/{sp}/annotations"):
            for n in parse(f"{neu}/{sp}/annotations/{x}")[1]:
                n_box[n] += 1
    res["neu"] = {"images_per_class": dict(n_img), "boxes_per_class": dict(n_box),
                  "image_sizes": dict(sizes), "total_images": sum(n_img.values())}
    # GC10
    folder_cls = collections.defaultdict(collections.Counter)
    n_xml = 0
    gsizes = collections.Counter()
    folders = {}
    for d in range(1, 11):
        fs = [f for f in os.listdir(f"{gc}/{d}") if f.lower().endswith(".jpg")]
        folders[d] = len(fs)
    for x in os.listdir(f"{gc}/lable"):
        n_xml += 1
        fn, objs = parse(f"{gc}/lable/{x}")
        root = ET.parse(f"{gc}/lable/{x}").getroot()
        folder = root.findtext("folder")
        for o in objs:
            folder_cls[folder][o] += 1
    for d in (1, 6, 10):
        f = sorted(os.listdir(f"{gc}/{d}"))[0]
        with Image.open(f"{gc}/{d}/{f}") as im:
            gsizes[f"{im.size[0]}x{im.size[1]} {im.mode}"] += 1
    res["gc10"] = {"images_per_folder": folders, "total_images": sum(folders.values()),
                   "xml_files": n_xml,
                   "box_names_per_folder": {k: dict(v) for k, v in sorted(folder_cls.items())},
                   "sample_sizes": dict(gsizes)}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "outputs/cross_dataset/data_audit.json")
