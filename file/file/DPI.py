from PIL import Image

# 打开图片文件
PATH = r'D:\pythoncase\cervical_PTV\visualization_results\random_cases_320_orthogonal_contours.png'
image = Image.open(PATH)  # 替换为你的图片路径

# 设置DPI
dpi = (800, 800)

# 保存图片并设置DPI
image.save(PATH, dpi=dpi)  # 输出文件路径

print("DPI修改完成！")