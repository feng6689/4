import cv2
import numpy as np

def process_image():
    # 读取图片
    img = cv2.imread('1.jpg')
    if img is None:
        print("无法读取图片1.jpg")
        return
    
    # 转换为HSV颜色空间，便于颜色检测
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 定义红色范围（两个范围，因为红色在HSV中是环绕的）
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 100, 100])
    upper_red2 = np.array([180, 255, 255])
    
    # 创建红色掩码
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    
    # 定义蓝色范围
    lower_blue = np.array([100, 100, 100])
    upper_blue = np.array([130, 255, 255])
    
    # 创建蓝色掩码
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # 处理红色圆形：在红色区域中检测圆形
    img2 = img.copy()
    
    # 找到红色区域的轮廓
    contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 检测红色圆形并消除
    for contour in contours_red:
        # 计算轮廓的面积
        area = cv2.contourArea(contour)
        if area < 100:  # 忽略太小的区域
            continue
        
        # 计算轮廓的圆形度
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        
        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        
        # 圆形度接近1表示是圆形（通常0.8以上可以认为是圆形）
        if circularity > 0.6:
            # 找到最小外接圆
            (x, y), radius = cv2.minEnclosingCircle(contour)
            center = (int(x), int(y))
            radius = int(radius)
            
            # 将圆形区域填充为白色
            cv2.circle(img2, center, radius, (255, 255, 255), -1)
    
    # 消除所有蓝色几何图形（直接填充蓝色区域为白色）
    img2[mask_blue > 0] = [255, 255, 255]
    
    # 保存图片2.jpg
    cv2.imwrite('2.jpg', img2)
    print("已生成图片2.jpg")
    
    # 第二步：处理图片2.jpg，将绿色几何图形变为红色
    hsv2 = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)
    
    # 定义绿色范围
    lower_green = np.array([35, 100, 100])
    upper_green = np.array([85, 255, 255])
    
    # 创建绿色掩码
    mask_green = cv2.inRange(hsv2, lower_green, upper_green)
    
    # 创建图片3的副本
    img3 = img2.copy()
    
    # 将绿色区域变为红色（BGR格式：红色是[0, 0, 255]）
    img3[mask_green > 0] = [0, 0, 255]
    
    # 保存图片3.jpg
    cv2.imwrite('3.jpg', img3)
    print("已生成图片3.jpg")
    
    print("处理完成！")

if __name__ == "__main__":
    process_image()
