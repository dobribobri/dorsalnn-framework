from typing import *
import numpy as np
import cv2 as cv
import shapely.geometry as geometry
from dorsalnn.globals import HandMode


class ROI:
    def __init__(self,
                 region: np.ndarray = None,
                 vertices: Sequence[Sequence[int]] = None,
                 error_code: int = 0):
        """
        :param region: выделенная из оригинального изображения область интереса
        :param vertices: все вершины соотв. многоугольника последовательно в координатах оригинального изображения
        :param error_code: код ошибки
        """
        self.region = region
        self.vertices = vertices
        self.error_code = error_code

    @classmethod
    def extract(cls,
                image: np.ndarray,
                rotate180: bool = True,
                mode: HandMode = HandMode.LEFT,
                desired_size: Tuple[int, int] = None) -> 'ROI':
        """
        :param image: оригинальное изображение в тонах серого
        :param rotate180: необходимо ли произвести поворот на 180 градусов, чтобы костяшки пальцев смотрели вверх?
        :param mode: левая или правая рука?
        :param desired_size: желаемый размер выделенной области интереса
        :return: объект класса ROI
        """
        assert len(image.shape) == 2, "Не 2D массив"

        # выполняем поворот
        if rotate180:
            image = cv.rotate(image, cv.ROTATE_180)

        # пороговая предобработка
        blur_img = cv.GaussianBlur(image, (5, 5), 0)
        _, thresh_img = cv.threshold(blur_img, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

        # выделение контуров
        contours, _ = cv.findContours(thresh_img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        lengths = [len(_) for _ in contours]
        contours = [_ for _ in contours if len(_) == max(lengths)]
        try:
            contours = contours[0]
        except IndexError:
            return ROI(error_code=-1)  # не получилось выделить ни одного контура

        # поиск ориентиров
        M = cv.moments(thresh_img)
        x_c = M['m10'] // M['m00']
        y_c = M['m01'] // M['m00']
        center_point = {'x': x_c, 'y': y_c}

        contours = contours.reshape(-1, 2)
        left_id = np.argmin(contours.sum(-1))
        contours = np.concatenate([contours[left_id:, :], contours[:left_id, :]])

        dist_c = np.sqrt(np.square(contours - [center_point['x'], center_point['y']]).sum(-1))
        f = np.fft.rfft(dist_c)

        cutoff = 15
        f_new = np.concatenate([f[:cutoff], 0 * f[cutoff:]])
        dist_c_1 = np.fft.irfft(f_new)

        derivative = np.diff(dist_c_1)
        sign_change = np.diff(np.sign(derivative)) / 2

        lms = {'x': [], 'y': []}
        for landmark in contours[np.where(sign_change > 0)[0]]:
            lms['x'].append(landmark[0])
            lms['y'].append(landmark[1])

        # выбор ориентиров
        try:
            y_rank = np.array(np.argsort(lms['y']))
            lms_sel = {'x': np.array(lms['x'])[y_rank][:3],
                       'y': np.array(lms['y'])[y_rank][:3]}
            x_rank = np.array(np.argsort(lms_sel['x']))
            lms_sel = {'x': lms_sel['x'][x_rank][[0, 2]],
                       'y': lms_sel['y'][x_rank][[0, 2]]}
        except IndexError:
            return ROI(error_code=-2)  # ошибка поиска ориентиров

        # выравнивание по выбранным ориентирам
        h, w = image.shape
        try:
            theta = np.arctan2((lms_sel['y'][1] - lms_sel['y'][0]),
                               (lms_sel['x'][1] - lms_sel['x'][0])) * 180 / np.pi
            R = cv.getRotationMatrix2D((int(lms_sel['x'][1]),
                                        int(lms_sel['y'][1])), theta, 1)
            point_1 = [lms_sel['x'][0], lms_sel['y'][0]]
            point_2 = [lms_sel['x'][1], lms_sel['y'][1]]
        except IndexError:
            return ROI(error_code=-3)  # ошибка выбора ориентиров

        align_img = cv.warpAffine(image, R, (w, h))
        point_1 = (R[:, :2] @ point_1 + R[:, -1]).astype(int)
        point_2 = (R[:, :2] @ point_2 + R[:, -1]).astype(int)

        # оценка расположения области интереса
        # t - top, b - bottom, l - left, r - right
        # tl_x, tl_y, br_x, br_y = 0, 0, 0, 0

        if 'L' in mode.value:
            tl_x = point_2[0] + int(point_2[0] * 0.05)
            tl_y = point_2[1] + int(4 * (point_2 - point_1)[0] // 3)
            br_x = point_1[0] - int(point_1[0] * 0.15)
            br_y = point_1[1] + (point_2 - point_1)[0] // 5
        else:
            tl_x = point_2[0] + int(point_2[0] * 0.1)
            tl_y = point_2[1] + int(4 * (point_2 - point_1)[0] // 3)
            br_x = point_1[0] - int(point_1[0] * 0.1)
            br_y = point_1[1] + (point_2 - point_1)[0] // 5
        bl_x, bl_y, tr_x, tr_y = tl_x, br_y, br_x, tl_y
        
        if desired_size:
            des_x, des_y = desired_size
            dx = tl_x - br_x - des_x
            br_x += dx // 2
            tl_x -= dx // 2
            dy = tl_y - br_y - des_y
            br_y += dy // 2
            tl_y -= dy // 2

        region = align_img[br_y:tl_y, br_x:tl_x]

        if desired_size:
            des_x, des_y = desired_size
            region = region[:des_y, :des_x]

        # возвращаемся к координатам оригинального изображения
        pt1 = (R[:, :2].T @ [tl_x, tl_y] - R[:, -1]).astype(int)
        pt2 = (R[:, :2].T @ [tr_x, tr_y] - R[:, -1]).astype(int)
        pt3 = (R[:, :2].T @ [br_x, br_y] - R[:, -1]).astype(int)
        pt4 = (R[:, :2].T @ [bl_x, bl_y] - R[:, -1]).astype(int)

        if rotate180:  # если в начале пришлось поворачивать на 180
            pt1 = np.array([w, h]) - pt1
            pt2 = np.array([w, h]) - pt2
            pt3 = np.array([w, h]) - pt3
            pt4 = np.array([w, h]) - pt4

        error_code = 0
        if np.any(np.hstack((pt1, pt2, pt3, pt4)) < 0):
            error_code = 1  # какая-либо из координат оказалась меньше нуля
        elif np.any(np.vstack((pt1, pt2, pt3, pt4))[:, 0] > w):
            error_code = 2  # выход за правую границу оригинального изображения
        elif np.any(np.vstack((pt1, pt2, pt3, pt4))[:, 1] > h):
            error_code = 3  # выход за нижнюю границу оригинального изображения
        elif np.abs((br_x - tl_x) * (br_y - tl_y)) < 30000:
            error_code = 4  # слишком маленькая площадь выделенной области интереса
        elif np.isnan(np.mean(region)):
            error_code = 5  # пустая область интереса или невалидные значения
        elif np.mean(region) < 50:
            error_code = 6  # слишком тусклое изображение или руку не предъявили
        elif np.mean(region) > 200:
            error_code = 7  # засветка
        else:
            pass

        return ROI(region, vertices=np.asarray([pt1, pt2, pt3, pt4]), error_code=error_code)

    def includes(self, point: Sequence[int]) -> bool:
        """
        Принадлежит ли точка области интереса?
        :param point: координаты точки
        :return: да/нет
        """
        if (self.vertices is not None) and not any(v is None for v in self.vertices):
            try:
                return geometry.Polygon(np.vstack(self.vertices)).contains(geometry.Point(*point))
            except Exception as e:
                print('Exception: {}'.format(str(e)))
                pass
        return False

    @property
    def center(self):
        x1, y1 = self.vertices[0]
        x2, y2 = self.vertices[1]
        x3, y3 = self.vertices[2]
        x4, y4 = self.vertices[3]
        k1 = (y3 - y1) / (x3 - x1)
        b1 = y1 - k1 * x1
        k2 = (y4 - y2) / (x4 - x2)
        b2 = y2 - k2 * x2
        x = (b2 - b1) / (k1 - k2)
        y = k1 * x + b1
        return x, y

    def __mul__(self, other) -> 'ROI':
        if (self.vertices is not None) and not any(v is None for v in self.vertices) and (
                other.vertices is not None) and not any(v is None for v in other.vertices):
            try:
                roi1 = geometry.Polygon(np.vstack(self.vertices))
                roi2 = geometry.Polygon(np.vstack(other.vertices))
                intersection = roi1.intersection(roi2)
                exterior_coords_sequence = intersection.exterior.coords
                exterior_coords_list = list(exterior_coords_sequence)
                self.vertices = np.asarray(exterior_coords_list[:-1])
            except Exception as e:
                print('Exception: {}'.format(str(e)))
                pass
        return self

    def __add__(self, other) -> 'ROI':
        if (self.vertices is not None) and not any(v is None for v in self.vertices) and (
                other.vertices is not None) and not any(v is None for v in other.vertices):
            try:
                roi1 = geometry.Polygon(np.vstack(self.vertices))
                roi2 = geometry.Polygon(np.vstack(other.vertices))
                union = roi1.union(roi2)
                exterior_coords_sequence = union.exterior.coords
                exterior_coords_list = list(exterior_coords_sequence)
                self.vertices = np.asarray(exterior_coords_list[:-1])
            except Exception as e:
                print('Exception: {}'.format(str(e)))
                pass
        return self
