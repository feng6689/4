import cv2
import numpy as np

# ==================== 可调整参数 ====================
# 颜色检测参数 (HSV范围)
# 红色有两个范围，因为在HSV色轮中红色是环绕的
RED_RANGE_1 = (np.array([0, 50, 50]), np.array([15, 255, 255]))   # 偏橙色的红
RED_RANGE_2 = (np.array([165, 50, 50]), np.array([180, 255, 255]))  # 偏紫色的红
BLUE_RANGE = (np.array([90, 50, 50]), np.array([140, 255, 255]))    # 蓝色
GREEN_RANGE = (np.array([30, 50, 50]), np.array([90, 255, 255]))    # 绿色

# 圆形检测参数
MIN_AREA = 150           # 最小面积（像素），小于此值的忽略
CIRCULARITY_THRESHOLD = 0.80  # 圆形度阈值 (0.0~1.0)，越大越严格
AREA_RATIO_THRESHOLD = 0.75   # 面积比阈值 (0.0~1.0)，越大越严格

# 形态学操作参数
MORPH_KERNEL_SIZE = 3    # 形态学核大小 (奇数)
DILATE_ITERATIONS = 1    # 膨胀次数
ERODE_ITERATIONS = 0     # 腐蚀次数

# 调试选项
SAVE_DEBUG_IMAGES = True  # 是否保存调试图像（掩码、轮廓等）
PRINT_DEBUG_INFO = True   # 是否打印详细调试信息
# ====================================================

def print_color_ranges():
    """打印当前颜色范围"""
    print("\n" + "="*60)
    print("当前颜色检测范围 (HSV):")
    print(f"  红色范围1: H={RED_RANGE_1[0][0]}~{RED_RANGE_1[1][0]}, S={RED_RANGE_1[0][1]}~{RED_RANGE_1[1][1]}, V={RED_RANGE_1[0][2]}~{RED_RANGE_1[1][2]}")
    print(f"  红色范围2: H={RED_RANGE_2[0][0]}~{RED_RANGE_2[1][0]}, S={RED_RANGE_2[0][1]}~{RED_RANGE_2[1][1]}, V={RED_RANGE_2[0][2]}~{RED_RANGE_2[1][2]}")
    print(f"  蓝色范围:  H={BLUE_RANGE[0][0]}~{BLUE_RANGE[1][0]}, S={BLUE_RANGE[0][1]}~{BLUE_RANGE[1][1]}, V={BLUE_RANGE[0][2]}~{BLUE_RANGE[1][2]}")
    print(f"  绿色范围:  H={GREEN_RANGE[0][0]}~{GREEN_RANGE[1][0]}, S={GREEN_RANGE[0][1]}~{GREEN_RANGE[1][1]}, V={GREEN_RANGE[0][2]}~{GREEN_RANGE[1][2]}")
    print("="*60)

def create_color_mask(hsv, lower, upper, kernel_size=3):
    """创建颜色掩码，并进行基本的形态学操作"""
    mask = cv2.inRange(hsv, lower, upper)
    
    # 形态学操作：闭运算填充小孔，开运算去噪点
    if kernel_size > 0:
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask

def analyze_contour_shape(contour):
    """分析轮廓的形状特征"""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    
    if perimeter == 0:
        return 0, 0, 0
    
    # 圆形度
    circularity = 4 * np.pi * (area / (perimeter * perimeter))
    
    # 最小外接圆
    (x, y), radius = cv2.minEnclosingCircle(contour)
    circle_area = np.pi * radius * radius
    
    # 面积比
    area_ratio = area / circle_area if circle_area > 0 else 0
    
    # 最小外接矩形
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box_area = cv2.contourArea(box)
    rect_ratio = area / box_area if box_area > 0 else 0
    
    return circularity, area_ratio, rect_ratio

def is_likely_circle(contour):
    """判断轮廓是否可能是圆形"""
    circularity, area_ratio, rect_ratio = analyze_contour_shape(contour)
    area = cv2.contourArea(contour)
    
    # 检查基本条件
    if area < MIN_AREA:
        return False, circularity, area_ratio, rect_ratio
    
    # 双重验证：圆形度和面积比都要达标
    is_circle = (circularity > CIRCULARITY_THRESHOLD) and (area_ratio > AREA_RATIO_THRESHOLD)
    
    return is_circle, circularity, area_ratio, rect_ratio

def process_image():
    # 打印参数信息
    if PRINT_DEBUG_INFO:
        print_color_ranges()
        print(f"\n圆形检测参数:")
        print(f"  最小面积: {MIN_AREA} 像素")
        print(f"  圆形度阈值: {CIRCULARITY_THRESHOLD}")
        print(f"  面积比阈值: {AREA_RATIO_THRESHOLD}")
        print(f"形态学操作参数:")
        print(f"  核大小: {MORPH_KERNEL_SIZE}x{MORPH_KERNEL_SIZE}")
        print(f"  膨胀次数: {DILATE_ITERATIONS}")
        print(f"  腐蚀次数: {ERODE_ITERATIONS}")
        print("="*60)
    
    # 读取图片
    img = cv2.imread('1.jpg')
    if img is None:
        print("错误：无法读取图片1.jpg，请检查文件路径")
        return
    
    print(f"\n原始图片尺寸: {img.shape[1]} x {img.shape[0]} 像素")
    
    # 轻微模糊减少噪点
    img_blur = cv2.GaussianBlur(img, (3, 3), 0)
    
    # 转换为HSV
    hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
    
    # 创建各种颜色掩码
    print("\n[步骤1] 创建颜色掩码...")
    
    # 红色掩码（两个范围）
    mask_red1 = create_color_mask(hsv, RED_RANGE_1[0], RED_RANGE_1[1], MORPH_KERNEL_SIZE)
    mask_red2 = create_color_mask(hsv, RED_RANGE_2[0], RED_RANGE_2[1], MORPH_KERNEL_SIZE)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    
    # 蓝色掩码
    mask_blue = create_color_mask(hsv, BLUE_RANGE[0], BLUE_RANGE[1], MORPH_KERNEL_SIZE)
    
    # 绿色掩码
    mask_green = create_color_mask(hsv, GREEN_RANGE[0], GREEN_RANGE[1], MORPH_KERNEL_SIZE)
    
    if PRINT_DEBUG_INFO:
        print(f"  红色区域像素数: {cv2.countNonZero(mask_red)}")
        print(f"  蓝色区域像素数: {cv2.countNonZero(mask_blue)}")
        print(f"  绿色区域像素数: {cv2.countNonZero(mask_green)}")
    
    # 保存调试图像
    if SAVE_DEBUG_IMAGES:
        cv2.imwrite('debug_mask_red.jpg', mask_red)
        cv2.imwrite('debug_mask_blue.jpg', mask_blue)
        cv2.imwrite('debug_mask_green.jpg', mask_green)
        print("  已保存调试掩码图像: debug_mask_red.jpg, debug_mask_blue.jpg, debug_mask_green.jpg")
    
    # ==================== 处理红色圆形 ====================
    print("\n[步骤2] 检测红色圆形...")
    
    # 找到红色区域的轮廓
    contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 创建用于标记红色圆形的掩码
    mask_red_circles = np.zeros_like(mask_red)
    
    # 创建用于调试的图像（显示所有检测到的轮廓）
    debug_contours_img = img.copy()
    debug_circles_img = img.copy()
    
    if PRINT_DEBUG_INFO:
        print(f"  检测到 {len(contours_red)} 个红色轮廓")
        print("\n  各红色轮廓分析:")
        print("  " + "-"*70)
        print(f"  {'编号':<6}{'面积':<12}{'圆形度':<12}{'面积比':<12}{'矩形比':<12}{'是否圆形':<10}")
        print("  " + "-"*70)
    
    for i, contour in enumerate(contours_red):
        area = cv2.contourArea(contour)
        is_circle, circularity, area_ratio, rect_ratio = is_likely_circle(contour)
        
        # 绘制所有轮廓到调试图像（不同颜色区分）
        color = (0, 255, 0) if is_circle else (0, 0, 255)  # 绿色=圆形，红色=非圆形
        cv2.drawContours(debug_contours_img, [contour], 0, color, 2)
        
        # 在图上标记编号
        if area >= MIN_AREA:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                label = f"{i+1}"
                cv2.putText(debug_contours_img, label, (cx-10, cy), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if PRINT_DEBUG_INFO and area >= MIN_AREA:
            status = "✓ 是圆形" if is_circle else "✗ 非圆形"
            print(f"  {i+1:<6}{area:<12.0f}{circularity:<12.3f}{area_ratio:<12.3f}{rect_ratio:<12.3f}{status:<10}")
        
        if is_circle:
            # 使用原始轮廓精确填充
            cv2.drawContours(mask_red_circles, [contour], 0, 255, -1)
            # 在调试图像上标记
            cv2.drawContours(debug_circles_img, [contour], 0, (0, 255, 0), -1)
    
    # 保存调试图像
    if SAVE_DEBUG_IMAGES:
        cv2.imwrite('debug_red_contours.jpg', debug_contours_img)
        cv2.imwrite('debug_red_circles_detected.jpg', debug_circles_img)
        cv2.imwrite('debug_mask_red_circles.jpg', mask_red_circles)
        print(f"\n  已保存调试图像:")
        print(f"    - debug_red_contours.jpg (绿色=检测为圆形, 红色=非圆形)")
        print(f"    - debug_red_circles_detected.jpg (检测到的圆形区域)")
        print(f"    - debug_mask_red_circles.jpg (圆形掩码)")
    
    print(f"\n  检测到 {cv2.countNonZero(mask_red_circles)} 像素的红色圆形区域")
    
    # ==================== 处理图像2：消除红色圆形和蓝色 ====================
    print("\n[步骤3] 生成图片2.jpg (消除红色圆形和所有蓝色图形)...")
    
    img2 = img.copy()
    
    # 形态学操作：精确控制边缘
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    kernel_small = np.ones((3, 3), np.uint8)
    
    # 对红色圆形掩码：轻微膨胀以覆盖边缘像素
    if DILATE_ITERATIONS > 0:
        mask_red_fill = cv2.dilate(mask_red_circles, kernel_small, iterations=DILATE_ITERATIONS)
    else:
        mask_red_fill = mask_red_circles.copy()
    
    # 对蓝色掩码：同样处理
    if DILATE_ITERATIONS > 0:
        mask_blue_fill = cv2.dilate(mask_blue, kernel_small, iterations=DILATE_ITERATIONS)
    else:
        mask_blue_fill = mask_blue.copy()
    
    # 填充为白色
    img2[mask_red_fill > 0] = [255, 255, 255]
    img2[mask_blue_fill > 0] = [255, 255, 255]
    
    # 保存图片2.jpg
    cv2.imwrite('2.jpg', img2)
    print("  已生成: 2.jpg")
    
    # ==================== 处理图像3：绿色变红色 ====================
    print("\n[步骤4] 生成图片3.jpg (绿色图形变为红色)...")
    
    img3 = img2.copy()
    
    # 创建img2的白色区域掩码（已被消除的区域）
    white_mask = cv2.inRange(img2, (255, 255, 255), (255, 255, 255))
    
    # 绿色区域 = 原始绿色区域 - 已经变白的区域
    green_to_change = cv2.bitwise_and(mask_green, cv2.bitwise_not(white_mask))
    
    # 轻微膨胀以覆盖边缘
    if DILATE_ITERATIONS > 0:
        green_to_change = cv2.dilate(green_to_change, kernel_small, iterations=1)
    
    # 将绿色区域变为红色（BGR格式：红色是[0, 0, 255]）
    img3[green_to_change > 0] = [0, 0, 255]
    
    # 保存图片3.jpg
    cv2.imwrite('3.jpg', img3)
    print("  已生成: 3.jpg")
    
    if PRINT_DEBUG_INFO:
        print(f"\n[统计信息]")
        print(f"  消除红色圆形: {cv2.countNonZero(mask_red_circles)} 像素")
        print(f"  消除蓝色图形: {cv2.countNonZero(mask_blue)} 像素")
        print(f"  绿色变红: {cv2.countNonZero(green_to_change)} 像素")
    
    print("\n" + "="*60)
    print("处理完成！")
    print("\n生成的文件:")
    print("  1. 2.jpg - 已消除红色圆形和所有蓝色图形")
    print("  2. 3.jpg - 在2.jpg基础上，绿色图形变为红色")
    if SAVE_DEBUG_IMAGES:
        print("\n调试图像（用于分析问题）:")
        print("  - debug_mask_red.jpg - 红色区域掩码")
        print("  - debug_mask_blue.jpg - 蓝色区域掩码")
        print("  - debug_mask_green.jpg - 绿色区域掩码")
        print("  - debug_red_contours.jpg - 红色轮廓分析（绿=圆形，红=非圆形）")
        print("  - debug_red_circles_detected.jpg - 检测到的红色圆形")
        print("  - debug_mask_red_circles.jpg - 红色圆形掩码")
    print("\n提示：根据调试图像和输出信息，可以调整代码顶部的参数")
    print("="*60)

if __name__ == "__main__":
    process_image()
