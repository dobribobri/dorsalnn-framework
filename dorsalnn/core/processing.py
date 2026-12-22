from typing import *
from functools import partial
import enum
import numpy as np
import cv2 as cv
from dorsalnn.globals import Types, HandMode, SignatureExtractionMethod
from dorsalnn.core.roi import ROI
from dorsalnn.core.signatures import KeypointSignature, BOVWSignature, EmbeddingSignature
from dorsalnn.core.models.classic import BagOfVisualWords
from dorsalnn.core.models.neural import TrainedEmbeddingModel
# from shapely import Polygon


class Operation(enum.Enum):
    APPLY_MASK = 'apply_mask'  # применить маску
    CENTER_CROP = 'center_crop'  # обрезать (из центра)
    EXTRACT_ROI = 'extract_roi'  # выделить область интереса (объект ROI)
    EXTRACT_ROI_WITH_STANDARD_MASK = 'extract_roi_after_standard_mask'
    SET_ROI = 'set_roi'  # задать область интереса геометрически по умолчанию
    REPLACE_WITH_ROI = 'overwrite_with_roi'  # заменить изображение его областью интереса
    ROI_CROP = 'roi_crop'  # вырезать ранее выделенную область интереса
    ROI_CROP_CENTER_NOTRANSFORM = 'roi_crop_from_center_without_transform'
    CROP_TO_SQUARE_CENTERED = 'crop_to_square_centered'
    FAST_DENOISING = 'fast_denoising'  # cv.fastNlMeansDenoising
    EQUALIZE_HIST = 'equalize_hist'  # cv.equalizeHist
    APPLY_ADAPTIVE_THRESHOLD = 'apply_adaptive_threshold'  # cv.adaptiveThreshold(image, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 33, 2)
    APPLY_HIGHPASS_FILTER = 'apply_highpass_filter'  # применить фильтр высоких частот
    APPLY_LOWPASS_FILTER = 'apply_lowpass_filter'  # применить фильтр низких частот
    RESIZE = 'resize'  # изменить размер изображения (лин. интерполяция)
    NORMALIZE = 'normalize'  # нормализовать значения в пикселях от 0 до 1
    EXTRACT_SIGNATURE = 'extract_signature'  # выделить биометрический шаблон (объект Signature)
    REPLACE_WITH_SIGNATURE = 'overwrite_with_signature'  # заменить изображение его биометрическим шаблоном
    CHECK_TOO_BRIGHT = 'check_too_bright'
    CHECK_TOO_DIM = 'check_too_dim'
    TAKE_NEGATIVE = 'take_negative'
    NOTHING = 'do_nothing'  # ничего не делать


def mask(img: Types.IMAGE) -> Types.IMAGE:
    _, thresh_img = cv.threshold(img, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    img = img[:, :] * (thresh_img > 1)
    return img


def lowpass_fft(img, cutoff=30, filter_type="gaussian", order=2):
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    dist = np.sqrt((y - crow) ** 2 + (x - ccol) ** 2)
    if filter_type == "ideal":
        mask = (dist <= cutoff).astype(np.float32)
    elif filter_type == "butterworth":
        mask = 1.0 / (1.0 + (dist / cutoff) ** (2 * order))
    else:
        mask = np.exp(-(dist ** 2) / (2 * cutoff ** 2))
    return np.fft.ifft2(np.fft.ifftshift(f * mask)).real


def highpass_fft(img, cutoff=15, filter_type="gaussian"):
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    dist = np.sqrt((y - crow) ** 2 + (x - ccol) ** 2)
    if filter_type == "ideal":
        mask = (dist > cutoff).astype(np.float32)              # жёсткий срез
    else:
        mask = 1.0 - np.exp(-(dist ** 2) / (2 * cutoff ** 2))  # плавный срез
    return np.fft.ifft2(np.fft.ifftshift(f * mask)).real


def crop_to_square_centered(img, white_thresh=245, pad_frac=0.05):
    h, w = img.shape[:2]

    # Приводим к grayscale
    gray = img

    # Маска объекта: всё, что темнее белого фона
    mask_ = cv.threshold(gray, white_thresh, 255, cv.THRESH_BINARY_INV)[1]

    ys, xs = np.nonzero(mask_)

    if len(xs) == 0:
        # Объект не найден — кадрируем по центру всего изображения
        cx, cy = w / 2, h / 2
    else:
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        pad = pad_frac * max(x1 - x0, y1 - y0)
        x0, x1 = max(0, x0 - pad), min(w - 1, x1 + pad)
        y0, y1 = max(0, y0 - pad), min(h - 1, y1 + pad)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    side = h  # ширина квадрата = высоте изображения

    if w >= side:
        # Обычный случай: обрезаем по ширине, центрируя на объекте
        left = int(round(cx - side / 2))
        left = max(0, min(left, w - side))   # не выходим за края
        cropped = img[:, left:left + side]
    else:
        # Редкий случай: изображение уже высоты —
        # обрезаем по высоте до квадрата w×w
        top = int(round(cy - w / 2))
        top = max(0, min(top, h - w))
        cropped = img[top:top + w, :]

    return cropped


class Img:
    def __init__(self, path_or_image: Union[Types.PATH, Types.IMAGE]):
        if isinstance(path_or_image, Types.PATH):
            self.path = path_or_image
            self.ret = None
            self.read()
        else:
            self.path = ''
            self.ret = path_or_image

        self.roi: Union[ROI, None] = None
        self.signature = None
        self.errors: bool = False
        self.error_log: list = []

    def read(self):
        image = cv.imread(self.path)
        self.ret = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    def apply(self, operation: Operation, **kwargs):

        # if self.errors:
        #     return self

        if operation == Operation.NOTHING:
            return self

        # noinspection PyBroadException
        # try:
        image = self.ret

        if operation == Operation.APPLY_MASK:
            mask_func = kwargs.get('mask')
            self.ret = mask_func(image)

        if operation == Operation.CENTER_CROP:
            crop_h, crop_w = kwargs.get('center_crop_sizes')
            x = image.shape[1] / 2 - crop_w / 2
            y = image.shape[0] / 2 - crop_h / 2
            self.ret = image[int(y):int(y + crop_h), int(x):int(x + crop_w)]

        if operation == Operation.CROP_TO_SQUARE_CENTERED:
            self.ret = crop_to_square_centered(image)

        if operation == Operation.CHECK_TOO_BRIGHT:
            if np.mean(image) > 200:
                self.errors = True
            self.ret = image

        if operation == Operation.CHECK_TOO_DIM:
            if np.mean(image) < 50:
                self.errors = True
            self.ret = image

        if operation in [Operation.SET_ROI, Operation.EXTRACT_ROI, Operation.EXTRACT_ROI_WITH_STANDARD_MASK, Operation.REPLACE_WITH_ROI]:
            roi_desired_sizes = kwargs.get('roi_desired_sizes', None)
            if roi_desired_sizes is None:
                desired_size = None
            else:
                roi_desired_h, roi_desired_w = roi_desired_sizes
                desired_size = (roi_desired_w, roi_desired_h)
            
            roi_error_code = 0
            if operation in [Operation.EXTRACT_ROI, Operation.EXTRACT_ROI_WITH_STANDARD_MASK, Operation.REPLACE_WITH_ROI]:
                if operation == Operation.EXTRACT_ROI_WITH_STANDARD_MASK:
                    img = mask(image)
                else:
                    img = image

                roi = ROI.extract(img,
                                  desired_size=desired_size,
                                  mode=kwargs.get('roi_mode'),
                                  rotate180=kwargs.get('roi_rotate180'))
                self.roi = roi
                roi_error_code = roi.error_code
            
            if (kwargs.get('roi_fallback', True) and (roi_error_code != 0)) or (operation == Operation.SET_ROI):
                roi_fallback_sizes = kwargs.get('roi_fallback_sizes', None)
                if roi_fallback_sizes is None:
                    roi_fallback_h, roi_fallback_w = 250, 250
                else:
                    roi_fallback_h, roi_fallback_w = roi_fallback_sizes
                    
                if roi_error_code:
                    self.errors = True
                    self.error_log.append('ROI extraction error code {}. Setting default roi position.'.format(roi_error_code))

                # set default roi position
                roi_center = kwargs.get('roi_fallback_center', None)
                if roi_center is None:
                    x, y = image.shape[1] // 2, image.shape[0] // 2
                else:
                    x, y = roi_center
                    
                x = x - roi_fallback_w // 2
                y = y - roi_fallback_h // 2
                
                coords = ((max(0, x), max(0, y)),
                          (min(x + roi_fallback_w, image.shape[1]), max(0, y)),
                          (min(x + roi_fallback_w, image.shape[1]), min(y + roi_fallback_h, image.shape[0])),
                          (max(0, x), min(y + roi_fallback_h, image.shape[0])),)
                self.roi = ROI(vertices=np.asarray(coords), error_code=roi_error_code)

            if operation == Operation.REPLACE_WITH_ROI:
                self.ret = self.roi.region

        if operation == Operation.ROI_CROP:
            pts_src = np.asarray(self.roi.vertices, dtype=np.float32)
            roi_desired_sizes = kwargs.get('roi_desired_sizes', None)
            if roi_desired_sizes is None:
                roi_desired_h, roi_desired_w = 250, 250
            else:
                roi_desired_h, roi_desired_w = roi_desired_sizes
            pts_dst = np.array(
                [[0, 0], [roi_desired_h - 1, 0],
                 [roi_desired_h - 1, roi_desired_w - 1], [0, roi_desired_w - 1]],
                dtype=np.float32,
            )
            matrix = cv.getPerspectiveTransform(pts_src, pts_dst)
            warped = cv.warpPerspective(image, matrix, (roi_desired_h, roi_desired_w))
            self.ret = warped

        if operation == Operation.ROI_CROP_CENTER_NOTRANSFORM:
            roi_center = kwargs.get('roi_fallback_center', None)
            try:
                x, y = self.roi.center
            except Exception as e:
                if roi_center is None:
                    x, y = image.shape[1] // 2, image.shape[0] // 2
                else:
                    x, y = roi_center
            if not x:
                if roi_center is None:
                    x, y = image.shape[1] // 2, image.shape[0] // 2
                else:
                    x, y = roi_center
            if not y:
                if roi_center is None:
                    x, y = image.shape[1] // 2, image.shape[0] // 2
                else:
                    x, y = roi_center
            if np.isnan(x) or np.isnan(y):
                if roi_center is None:
                    x, y = image.shape[1] // 2, image.shape[0] // 2
                else:
                    x, y = roi_center
            crop_h, crop_w = kwargs.get('roi_crop_sizes')
            x = x - crop_w / 2
            y = y - crop_h / 2
            if x < 0:
                x = 0
            if y < 0:
                y = 0
            if x + crop_w > image.shape[1]:
                x = image.shape[1] - crop_w
            if y + crop_h > image.shape[0]:
                y = image.shape[0] - crop_h

            self.ret = image[int(y):int(y + crop_h), int(x):int(x + crop_w)]


        if operation == Operation.FAST_DENOISING:
            self.ret = cv.fastNlMeansDenoising(image)

        if operation == Operation.EQUALIZE_HIST:
            self.ret = cv.equalizeHist(image)

        if operation == Operation.APPLY_ADAPTIVE_THRESHOLD:
            self.ret = cv.adaptiveThreshold(image, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 33, 2)

        if operation in [Operation.APPLY_HIGHPASS_FILTER, Operation.APPLY_LOWPASS_FILTER]:
            # dft = cv.dft(np.float32(image), flags=cv.DFT_COMPLEX_OUTPUT)
            # dft_shift = np.fft.fftshift(dft)
            #
            # rows, cols = image.shape
            # crow, ccol = rows // 2, cols // 2
            # mask_low = np.zeros((rows, cols, 2), np.uint8)
            #
            # s = kwargs.get('filter_strength')
            # mask_low[crow - s:crow + s, ccol - s:ccol + s] = 1

            alpha = kwargs.get('filter_strength')
            hp_sp = highpass_fft(image, cutoff=15, filter_type='gaussian')

            if operation == Operation.APPLY_LOWPASS_FILTER:
                # # noinspection DuplicatedCode
                # fshift_low = dft_shift * mask_low
                #
                # f_ishift_low = np.fft.ifftshift(fshift_low)
                # img_low = cv.idft(f_ishift_low)
                # img_low = cv.magnitude(img_low[:, :, 0], img_low[:, :, 1])
                #
                # self.ret = cv.normalize(img_low, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

                self.ret = np.clip(image.astype(np.float32) - alpha * hp_sp, 0, 255).astype(np.uint8)

            elif operation == Operation.APPLY_HIGHPASS_FILTER:
                # mask_high = 1 - mask_low
                #
                # fshift_high = dft_shift * mask_high
                #
                # f_ishift_high = np.fft.ifftshift(fshift_high)
                # img_high = cv.idft(f_ishift_high)
                # img_high = cv.magnitude(img_high[:, :, 0], img_high[:, :, 1])
                #
                # self.ret = cv.normalize(img_high, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

                self.ret = np.clip(image.astype(np.float32) + alpha * hp_sp, 0, 255).astype(np.uint8)

            else:
                pass

        if operation == Operation.RESIZE:
            resize_h, resize_w = kwargs.get('shape_resized')
            self.ret = cv.resize(image, (resize_w, resize_h))

        if operation == Operation.TAKE_NEGATIVE:
            self.ret = 255 - image

        if operation == Operation.NORMALIZE:
            self.ret = image.astype(np.float32) / 255.

        if operation in [Operation.EXTRACT_SIGNATURE, Operation.REPLACE_WITH_SIGNATURE]:
            method = kwargs.get('signature_extraction_method')
            if method in [SignatureExtractionMethod.SIFT]:
                self.signature = KeypointSignature.extract_from(image, method, roi=self.roi)
                # print(kwargs)
                trained_bovw_model = kwargs.get('trained_bovw_model')
                if trained_bovw_model.dictionary is not None:
                    bowv_signature = BOVWSignature(trained_bowv_model=trained_bovw_model)
                    bowv_signature.ks = self.signature
                    self.signature = bowv_signature
            else:
                trained_model = kwargs.get('trained_embedding_model')
                normalize_embeddings = kwargs.get('normalize_embeddings')
                self.signature = EmbeddingSignature.extract_from(image, trained_model, normalize=normalize_embeddings)
            if operation == Operation.REPLACE_WITH_SIGNATURE:
                self.ret = self.signature

        # except Exception as e:
        #     self.errors = True
        #     self.error_log.append(str(e))    
        #     print(str(e))

        return self

    def tuple(self):
        return self.get(err=True, obj=False)

    def get(self, err: bool = False, obj: bool = False):
        error = int(self.errors)
        if err:
            if obj:
                return error, self
            else:
                return error, self.ret
        else:
            if obj:
                return self
            else:
                return self.ret


class Parameters:
    def __init__(self,
                 *operations,
                 mask_func: Callable[[Types.IMAGE], Types.IMAGE] = mask,
                 center_crop_sizes: Tuple[int, int] = (256, 256),
                 roi_desired_sizes: Tuple[int, int] = None,
                 roi_crop_sizes: Tuple[int, int] = (244, 244),
                 roi_mode: HandMode = HandMode.BOTH, 
                 roi_rotate180: bool = True,
                 roi_fallback: bool = True,
                 roi_fallback_center: Tuple[int, int] = None,
                 roi_fallback_sizes: Tuple[int, int] = (250, 250),
                 filter_strength: float = 1,
                 shape_resized: Tuple[int, int] = (256, 256),
                 signature_extraction_method: SignatureExtractionMethod = SignatureExtractionMethod.SIFT,
                 trained_bovw_model: BagOfVisualWords = BagOfVisualWords(),
                 trained_embedding_model: TrainedEmbeddingModel = TrainedEmbeddingModel(),
                 normalize_embeddings: bool = True,
                 ):
        """
        :param operations: перечисление операций, которые будут применены к изображению (см. Operations)
        :param mask_func: функция маски
        :param center_crop_sizes: размеры вырезаемого куска
        :param roi_rotate180: перед выделением области интереса отразить изображение по вертикали
        :param roi_mode: левая или правая рука?
        :param roi_desired_sizes: желаемые размеры области интереса
        :param roi_fallback: если область интереса была выделена с ошибками, то установить положение по умолчанию
        :param roi_fallback_center: центр области интереса по умолчанию (если None, то берется центр изображения)
        :param roi_fallback_sizes: размеры области интереса по умолчанию (если None, то область - 250х250 пикс.)
        :param filter_strength: "сила" фильтра
        :param shape_resized: новый размер изображения
        :param signature_extraction_method: SIFT, ...[TBD]
        :param trained_bovw_model: натренированная модель Bag-of-visual-words
        :param trained_embedding_model: натренированная нейросетевая модель для расчета эмбеддингов [TBD]
        :param normalize_embeddings: нормализовать эмбеддинги [TBD]
        """
        self.operations = operations

        self.mask = mask_func

        self.center_crop_sizes = center_crop_sizes

        self.roi_desired_sizes = roi_desired_sizes
        self.roi_crop_sizes = roi_crop_sizes
        self.roi_rotate180 = roi_rotate180
        self.roi_mode = roi_mode
        self.roi_fallback = roi_fallback
        self.roi_fallback_center = roi_fallback_center
        self.roi_fallback_sizes = roi_fallback_sizes

        self.filter_strength = filter_strength

        self.shape_resized = shape_resized

        self.signature_extraction_method = signature_extraction_method
        self.trained_bovw_model = trained_bovw_model
        self.trained_embedding_model = trained_embedding_model
        self.normalize_embeddings = normalize_embeddings


def preprocess(
        path_or_image: Union[Types.PATH, Types.IMAGE],
        parameters: Parameters = Parameters(),
        from_numpy: bool = False,
    ) -> Img:

    if from_numpy and isinstance(path_or_image, Types.PATH):
        image = np.load(path_or_image)
        img = Img(image)
    else:
        img = Img(path_or_image)

    for operation in parameters.operations:
        img = img.apply(operation, **parameters.__dict__)

    return img


def parametrize(parameters: Parameters = Parameters(), from_numpy: bool = False):
    return partial(preprocess, parameters=parameters, from_numpy=from_numpy)
