import json
import cv2
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
import numpy as np
import os
from collections import Counter
from datetime import datetime

# المسارات
images_dir = r'C:\Users\DELL\OneDrive\Desktop\dataset\instance_version\train'
ann_file   = r'C:\Users\DELL\OneDrive\Desktop\dataset\instance_version\instances_train_trashcan.json'
output_dir = r'C:\Users\DELL\OneDrive\Desktop\dataset\processed'
os.makedirs(output_dir, exist_ok=True)

# 1. تحميل COCO
coco = COCO(ann_file)
# 2. تصفية الفئات
print(" Filtering: Removing non-trash categories")
all_categories   = coco.loadCats(coco.getCatIds())
trash_categories = [cat for cat in all_categories if cat['name'].startswith('trash_')]
trash_cat_ids    = [cat['id'] for cat in trash_categories]

print(f"\nTotal categories: {len(all_categories)}")
print(f"Trash categories: {len(trash_categories)}")
print("\nTrash categories:")
for cat in trash_categories:
    print(f"  - {cat['name']}")

# 3. تصفية الـAnnotations
all_anns   = coco.dataset['annotations']
trash_anns = [ann for ann in all_anns if ann['category_id'] in trash_cat_ids]

print(f"\nTotal annotations: {len(all_anns)}")
print(f"Trash annotations: {len(trash_anns)}")
print(f"Removed: {len(all_anns) - len(trash_anns)}")

# 4. تصفية الصور: فقط التي تحتوي Trash
trash_img_ids = list(set([ann['image_id'] for ann in trash_anns]))
total_imgs    = len(coco.dataset['images'])

print(f"\nTotal images: {total_imgs}")
print(f"Images with trash: {len(trash_img_ids)}")
print(f"Removed: {total_imgs - len(trash_img_ids)}")

# 5. إحصائيات الكائنات لكل صورة
img_obj_count      = Counter([ann['image_id'] for ann in trash_anns])
images_with_1_obj  = sum(1 for c in img_obj_count.values() if c == 1)
images_with_multi  = sum(1 for c in img_obj_count.values() if c > 1)
max_objects        = max(img_obj_count.values()) if img_obj_count else 0
avg_objects        = np.mean(list(img_obj_count.values())) if img_obj_count else 0

print(" Objects per Image Statistics")
print(f"Images with 1 object: {images_with_1_obj}")
print(f"Images with 2+ objects: {images_with_multi}")
print(f"Max objects in single image: {max_objects}")
print(f"Average objects per image: {avg_objects:.2f}")

# 6. توزيع الفئات
cat_counts_filtered = Counter([ann['category_id'] for ann in trash_anns])
category_map        = {cat['id']: cat['name'] for cat in trash_categories}
cat_counts_named    = {category_map[cat_id]: count for cat_id, count in cat_counts_filtered.items()}

print(" Category Distribution")
for cat_name, count in sorted(cat_counts_named.items(), key=lambda x: x[1], reverse=True):
    print(f"  - {cat_name}: {count} objects")

# 7. حفظ JSON المصفّى الواحد
print(" Saving filtered COCO JSON")

filtered_images = [img for img in coco.dataset['images'] if img['id'] in trash_img_ids]

all_coco = {
    "info": {
        "description": "Filtered TrashCan Dataset - Trash Only",
        "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    },
    "licenses": [],
    "images": filtered_images,
    "annotations": trash_anns,
    "categories": trash_categories
}

all_json_path = os.path.join(output_dir, 'trash_all_filtered.json')
with open(all_json_path, 'w') as f:
    json.dump(all_coco, f)

print(f" Saved: {all_json_path}")
print(f"\n File contains:")
print(f"  - Images: {len(filtered_images)}")
print(f"  - Annotations: {len(trash_anns)}")
print(f"  - Categories: {len(trash_categories)}")

# 8. رسم بياني للتوزيع
print(" Creating category distribution chart")

cat_counts_sorted  = dict(sorted(cat_counts_named.items(), key=lambda x: x[1], reverse=True))
cat_names_chart    = list(cat_counts_sorted.keys())
cat_values_chart   = list(cat_counts_sorted.values())

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].bar(cat_names_chart, cat_values_chart, color='skyblue', edgecolor='black')
axes[0].set_xlabel('Category', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Number of Objects', fontsize=12, fontweight='bold')
axes[0].set_title('Distribution of Trash Categories (Bar Chart)', fontsize=14, fontweight='bold')
axes[0].tick_params(axis='x', rotation=45)
for i, v in enumerate(cat_values_chart):
    axes[0].text(i, v + 20, str(v), ha='center', fontsize=9, fontweight='bold')

colors = plt.cm.Set3(range(len(cat_names_chart)))
axes[1].pie(cat_values_chart, labels=cat_names_chart, autopct='%1.1f%%', startangle=90, colors=colors)
axes[1].set_title('Distribution of Trash Categories (Pie Chart)', fontsize=14, fontweight='bold')

plt.tight_layout()
chart_path = os.path.join(output_dir, 'category_distribution.png')
plt.savefig(chart_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"✅ Chart saved: {chart_path}")

# 9. الملخص النهائي
print(" FINAL SUMMARY")
print(f"\n Filtered Dataset:")
print(f"  - Total images: {len(trash_img_ids)}")
print(f"  - Total categories: {len(trash_categories)}")
print(f"  - Total annotations: {len(trash_anns)}")
print(f"  - Avg objects/image: {avg_objects:.2f}")
print(f"\n Output files:")
print(f"  - JSON: {all_json_path}")
print(f"  - Chart: {chart_path}")

# 10. عرض بعض الصور
print("Showing sample images with bounding boxes")

num_samples = 5
sample_img_ids = list(trash_img_ids)[:num_samples]

for img_id in sample_img_ids:
    img_info = coco.loadImgs(img_id)[0]
    img_path = img_info["file_name"]

    if not os.path.exists(img_path):
        print(f" Image not found on disk: {img_path}")
        continue

    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    ann_ids = coco.getAnnIds(imgIds=[img_id], catIds=trash_cat_ids, iscrowd=None)
    anns    = coco.loadAnns(ann_ids)

    plt.figure(figsize=(8, 8))
    plt.imshow(img_rgb)
    plt.axis('off')

    for ann in anns:
        x, y, w, h = ann['bbox']
        cat_name   = category_map[ann['category_id']]
        rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor='red', linewidth=2)
        plt.gca().add_patch(rect)
        plt.text(x, y-5, cat_name, color='yellow', fontsize=8, fontweight='bold')

    plt.title(f"Image ID: {img_id}")
    plt.show()

print(" Visual check done")
