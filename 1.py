import cv2
import numpy as np

def process_image():
    # 读取图片
    img = cv2.imread('1.jpg')
    if img is None:
        print("无法读取图片1.jpg")
        return
    
    # 轻微模糊以减少噪点，提高边缘检测质量
    img_blur = cv2.GaussianBlur(img, (3, 3), 0)
    
    # 转换为HSV颜色空间
    hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
    
    # 定义红色范围（更精确，包含更多色调范围）
    lower_red1 = np.array([0, 43, 46])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([156, 43, 46])
    upper_red2 = np.array([180, 255, 255])
    
    # 创建红色掩码
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    
    # 定义蓝色范围（更精确）
    lower_blue = np.array([100, 43, 46])
    upper_blue = np.array([124, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # 定义绿色范围
    lower_green = np.array([35, 43, 46])
    upper_green = np.array([77, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    # 形态学操作：闭运算（先膨胀后腐蚀）填充小孔洞，连接相邻区域
    kernel = np.ones((5, 5), np.uint8)
    kernel_small = np.ones((3, 3), np.uint8)
    
    # 对红色掩码进行闭运算
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)
    # 开运算去除小噪点
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel_small)
    
    # 对蓝色掩码进行闭运算
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel_small)
    
    # 图片2：消除红色圆形和所有蓝色图形
    img2 = img.copy()
    
    # 创建用于红色圆形的掩码
    mask_red_circles = np.zeros_like(mask_red)
    
    # 找到红色区域的轮廓
    contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 检测红色圆形并标记
    for contour in contours_red:
        # 计算轮廓的面积
        area = cv2.contourArea(contour)
        if area < 200:  # 忽略太小的区域
            continue
        
        # 计算轮廓的周长
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        
        # 计算圆形度
        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        
        # 计算最小外接圆
        (x, y), radius = cv2.minEnclosingCircle(contour)
        circle_area = np.pi * radius * radius
        
        # 计算面积比（轮廓面积 / 最小外接圆面积）
        area_ratio = area / circle_area if circle_area > 0 else 0
        
        # 圆形度接近1 且 面积比接近1 表示是真正的圆形
        # 使用更高的阈值，确保只删除真正的圆形
        if circularity > 0.85 and area_ratio > 0.7:
            # 使用原始轮廓精确填充
            cv2.drawContours(mask_red_circles, [contour], 0, 255, -1)
    
    # 对红色圆形掩码进行轻微膨胀以覆盖边缘
    mask_red_circles = cv2.dilate(mask_red_circles, kernel_small, iterations=1)
    mask_blue = cv2.dilate(mask_blue, kernel_small, iterations=1)
    
    # 使用精确的掩码填充为白色 - 使用inpaint技术来获得更平滑的边缘
    # 首先创建一个稍微大一点的掩码用于inpaint
    inpaint_mask_red = cv2.dilate(mask_red_circles, kernel, iterations=2)
    inpaint_mask_blue = cv2.dilate(mask_blue, kernel, iterations=2)
    
    # 组合掩码
    inpaint_mask = cv2.bitwise_or(inpaint_mask_red, inpaint_mask_blue)
    
    # 使用inpaint来填充，获得更自然的边缘
    # 注意：inpaint会用周围像素填充，但我们需要纯白色
    # 所以先用inpaint获得平滑边缘，然后再填充为白色
    
    # 方法1：直接填充为白色，但使用膨胀的掩码确保覆盖边缘
    # 先创建一个稍微大的掩码
    fill_mask_red = cv2.dilate(mask_red_circles, kernel_small, iterations=2)
    fill_mask_blue = cv2.dilate(mask_blue, kernel_small, iterations=2)
    
    # 然后再进行一次腐蚀，确保不会填充太多
    fill_mask_red = cv2.erode(fill_mask_red, kernel_small, iterations=1)
    fill_mask_blue = cv2.erode(fill_mask_blue, kernel_small, iterations=1)
    
    # 填充为白色
    img2[fill_mask_red > 0] = [255, 255, 255]
    img2[fill_mask_blue > 0] = [255, 255, 255]
    
    # 保存图片2.jpg
    cv2.imwrite('2.jpg', img2)
    print("已生成图片2.jpg")
    
    # 第二步：处理绿色区域
    # 对绿色掩码进行形态学操作
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, kernel)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel_small)
    
    # 图片3：基于img2，将绿色区域变为红色
    img3 = img2.copy()
    
    # 在img2中找到绿色区域（因为有些绿色可能被之前的操作覆盖了）
    # 但更好的方法是：只对原始图片中的绿色区域，且在img2中没有被变白的区域进行操作
    
    # 方法：获取原始绿色区域，然后排除已经被变白的区域
    # 创建img2的白色区域掩码
    white_mask = cv2.inRange(img2, (255, 255, 255), (255, 255, 255))
    
    # 绿色区域 = 原始绿色区域 - 已经变白的区域
    green_to_change = cv2.bitwise_and(mask_green, cv2.bitwise_not(white_mask))
    
    # 对绿色区域进行形态学操作
    green_to_change = cv2.dilate(green_to_change, kernel_small, iterations=1)
    
    # 将绿色区域变为红色
    img3[green_to_change > 0] = [0, 0, 255]
    
    # 保存图片3.jpg
    cv2.imwrite('3.jpg', img3)
    print("已生成图片3.jpg")
    
    # 调试信息
    print(f"红色轮廓数量: {len(contours_red)}")
    print(f"红色圆形掩码像素数: {cv2.countNonZero(mask_red_circles)}")
    print(f"蓝色掩码像素数: {cv2.countNonZero(mask_blue)}")
    print(f"绿色掩码像素数: {cv2.countNonZero(green_to_change)}")
    
    print("处理完成！")

if __name__ == "__main__":
    process_image()
