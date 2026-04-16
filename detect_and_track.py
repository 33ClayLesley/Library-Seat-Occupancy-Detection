import os
import cv2
import time
import torch
import argparse
from pathlib import Path
import numpy as np
from numpy import random
from random import randint
import torch.backends.cudnn as cudnn

from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import check_img_size, check_requirements, \
                check_imshow, non_max_suppression, apply_classifier, \
                scale_coords, xyxy2xywh, strip_optimizer, set_logging, \
                increment_path
from utils.plots import plot_one_box
from utils.torch_utils import select_device, load_classifier, \
                time_synchronized, TracedModel
from utils.download_weights import download

#For SORT tracking
import skimage
from sort import *

# 引入写好的 logger
from seat_logger import sys_logger


# ==========================================
# 全局变量
# ==========================================
candidates = {}       
item_candidates = {}  
next_candidate_id = 0
seats = {}            
next_seat_id = 1

def init_seats():
    global seats, next_seat_id, candidates, item_candidates, next_candidate_id
    seats = {}
    candidates = {}
    item_candidates = {} 
    next_seat_id = 1
    next_candidate_id = 0

def get_center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

def get_distance(box1, box2):
    c1 = get_center(box1)
    c2 = get_center(box2)
    return ((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)**0.5

def get_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    if area1 + area2 - intersection == 0: return 0
    return intersection / (area1 + area2 - intersection)

def is_item_connected_to_seat(item_box, seat_box, opt=None):
    """
    【智能物品匹配 - 消融实验受控版】
    """
    sx1, sy1, sx2, sy2 = seat_box 
    ix1, iy1, ix2, iy2 = item_box 
    
    item_cx = (ix1 + ix2) / 2
    item_cy = (iy1 + iy2) / 2
    
    seat_width = sx2 - sx1
    seat_height = sy2 - sy1
    
    # 【实验开关 1：空间扩展匹配】
    if opt and getattr(opt, 'use_spatial_match', False):
        width_ratio = 0.5
        height_top_ratio = 2.5
    else:
        # Baseline 保守范围
        width_ratio = 0.2
        height_top_ratio = 1.2
        
    horizontal_match = (sx1 - seat_width * width_ratio) < item_cx < (sx2 + seat_width * width_ratio)
    vertical_top_limit = sy1 - (seat_height * height_top_ratio) 
    vertical_bottom_limit = sy2 + (seat_height * 0.2)
    
    vertical_match = vertical_top_limit < item_cy < vertical_bottom_limit
    
    return horizontal_match and vertical_match

def draw_styled_box(img, x1, y1, x2, y2, color, label):
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (t_w, t_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    c2 = x1 + t_w + 5, y1 - t_h - 5
    cv2.rectangle(img, (x1, y1), c2, color, -1, cv2.LINE_AA)
    text_color = (255, 255, 255) 
    if color == (0, 255, 255): text_color = (0, 0, 0) 
    cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1, cv2.LINE_AA)

# ==========================================
# 核心函数: draw_boxes (消融实验终极融合版)
# ==========================================
# 【注意】定义处加了 opt=None 接收遥控器
# ==========================================
# 核心函数: draw_boxes (集成工业级审计日志版)
# ==========================================
def draw_boxes(img, bbox, identities=None, categories=None, names=None, save_with_object_id=False, path=None, offset=(0, 0), current_time=None, opt=None):
    global seats, next_seat_id, candidates, item_candidates, next_candidate_id
    
    if current_time is None: current_time = time.time()
    img_h, img_w = img.shape[:2]
    
    use_memory = opt and getattr(opt, 'use_memory', False)
    use_reverse_init = opt and getattr(opt, 'use_reverse_init', False)
    use_anti_interference = opt and getattr(opt, 'use_anti_interference', False)
    
    TIME_TO_CONFIRM_SEAT = 3.0   
    MAX_MOVE_DISTANCE = 50.0     
    TIME_TO_OCCUPY = 20.0        
    MATCH_IOU_THRESH = 0.2       
    TIME_BUFFER_PERSON_LOST = 3.0 
    TIME_BUFFER_DELETE = 1.0     
    EDGE_MARGIN = 20 
    MIN_SITTING_TIME_FOR_MEMORY = 10.0
    
    CAT_PERSON = 0
    CAT_ITEMS = [24, 26, 39, 41, 63, 64, 66, 67, 73] 

    current_persons = []
    current_items = []

    for i, box in enumerate(bbox):
        cat = int(categories[i]) if categories is not None else 0
        x1, y1, x2, y2 = [int(val) for val in box]
        x1 += offset[0]; x2 += offset[0]
        y1 += offset[1]; y2 += offset[1]
        coord = (x1, y1, x2, y2)
        
        if cat == CAT_PERSON:
            current_persons.append(coord)
        elif cat in CAT_ITEMS:
            current_items.append(coord)
            cv2.rectangle(img, (x1, y1), (x2, y2), (203, 192, 255), 1) 

    matched_person_indices = set()
    matched_item_indices = set() 
    active_seat_ids = set() 

    # ==========================================
    # 步骤 A: 检查已有座位
    # ==========================================
    for sid, s_data in seats.items():
        seat_box = s_data['coords'] 
        current_status = s_data['status']
        
        is_person_in_seat = False
        for i, p_box in enumerate(current_persons):
            if get_iou(p_box, seat_box) > MATCH_IOU_THRESH:
                is_person_in_seat = True
                matched_person_indices.add(i)
                active_seat_ids.add(sid)
                
                seats[sid]['last_seen_person'] = current_time
                seats[sid]['start_empty_time'] = 0 
                
                if 'first_seated_time' not in s_data:
                    s_data['first_seated_time'] = current_time
                break 
        
        if not is_person_in_seat and 'first_seated_time' in s_data and current_status == 'active':
             s_data['last_sitting_duration'] = current_time - s_data['first_seated_time']
             del s_data['first_seated_time']

        time_since_person_left = current_time - seats[sid]['last_seen_person']

        if is_person_in_seat or time_since_person_left < TIME_BUFFER_PERSON_LOST:
            # 【日志插桩】：如果之前是警告或占座状态，现在人回来了，记录警报解除
            if current_status in ['warning', 'occupying']:
                sys_logger.state(f"Seat-{sid}: 人员返回落座，防抖缓冲生效，状态恢复为[正常].")
                
            seats[sid]['status'] = 'active'
            draw_styled_box(img, seat_box[0], seat_box[1], seat_box[2], seat_box[3], (255, 144, 30), f"PersonID:{sid}")
        
        else:
            if current_status in ['warning', 'occupying']:
                if s_data['start_empty_time'] == 0:
                    seats[sid]['start_empty_time'] = current_time 
                
                elapsed = current_time - seats[sid]['start_empty_time']
                if elapsed > TIME_TO_OCCUPY:
                    # 【日志插桩】：倒计时结束，确诊占座！
                    if current_status != 'occupying':
                        sys_logger.alert(f"Seat-{sid}: 20秒倒计时结束！确诊占座，已触发系统红色警报！")
                    seats[sid]['status'] = 'occupying'
                    color = (0, 0, 255)
                    label = f"Seat:{sid} OCCUPIED!"
                else:
                    seats[sid]['status'] = 'warning'
                    remaining = max(0, TIME_TO_OCCUPY - elapsed)
                    color = (0, 255, 255)
                    label = f"Seat:{sid} Warn ({int(remaining)}s)"
                
                draw_styled_box(img, seat_box[0], seat_box[1], seat_box[2], seat_box[3], color, label)
            
            else:
                has_items = False
                for i, item_box in enumerate(current_items):
                    if is_item_connected_to_seat(item_box, seat_box, opt):
                        has_items = True
                        matched_item_indices.add(i) 
                        break
                
                should_warn = False
                reason = ""
                if has_items:
                    should_warn = True
                    reason = "检测到遗留物品"
                else:
                    if use_memory:
                        last_duration = s_data.get('last_sitting_duration', 0)
                        if last_duration > MIN_SITTING_TIME_FOR_MEMORY:
                            should_warn = True
                            reason = "时序记忆兜底生效"
                
                if should_warn:
                    # 【日志插桩】：刚触发警告，开始倒计时
                    if current_status != 'warning':
                        sys_logger.warning(f"Seat-{sid}: {reason}，状态变更为[警告]，开始 20秒倒计时.")
                        
                    seats[sid]['status'] = 'warning'
                    if s_data['start_empty_time'] == 0:
                        seats[sid]['start_empty_time'] = current_time 
                    draw_styled_box(img, seat_box[0], seat_box[1], seat_box[2], seat_box[3], (0, 255, 255), f"Seat:{sid} Warn (20s)")
                else:
                    if s_data['start_empty_time'] == 0:
                        seats[sid]['start_empty_time'] = current_time
                    if current_time - seats[sid]['start_empty_time'] > TIME_BUFFER_DELETE:
                        # 【日志插桩】：注销长期空座位
                        if current_status != 'delete_me':
                            sys_logger.info(f"Seat-{sid}: 目标长期丢失且无物品，标记为注销.")
                        seats[sid]['status'] = 'delete_me'

    # ==========================================
    # 步骤 B1: 【人】创建新座位
    # ==========================================
    unmatched_persons = [p for i, p in enumerate(current_persons) if i not in matched_person_indices]
    for p_box in unmatched_persons:
        
        if use_anti_interference:
            if (p_box[0] < EDGE_MARGIN or p_box[1] < EDGE_MARGIN or 
                p_box[2] > img_w - EDGE_MARGIN or p_box[3] > img_h - EDGE_MARGIN):
                continue

        overlap = False
        for sid, s_data in seats.items():
            if get_iou(p_box, s_data['coords']) > 0.1:
                if not use_anti_interference:
                    seats[sid]['coords'] = p_box 
                seats[sid]['status'] = 'active'
                seats[sid]['last_seen_person'] = current_time
                overlap = True
                break
        if overlap: continue

        best_c_id = None
        best_iou = 0
        for c_id, c_data in candidates.items():
            iou = get_iou(p_box, c_data['coords'])
            if iou > 0.3 and iou > best_iou: best_iou = iou; best_c_id = c_id
        
        if best_c_id is not None:
            cid = best_c_id
            candidates[cid]['last_seen'] = current_time
            if get_distance(p_box, candidates[cid]['first_coords']) > MAX_MOVE_DISTANCE:
                candidates[cid]['first_coords'] = p_box; candidates[cid]['first_seen'] = current_time; candidates[cid]['coords'] = p_box
            else:
                candidates[cid]['coords'] = p_box
                if current_time - candidates[cid]['first_seen'] > TIME_TO_CONFIRM_SEAT:
                    new_sid = next_seat_id
                    seats[new_sid] = {'coords': p_box, 'last_seen_person': current_time, 'status': 'active', 'start_empty_time': 0}
                    next_seat_id += 1
                    del candidates[cid]
                    # 【日志插桩】：成功建座
                    sys_logger.info(f"Seat-{new_sid}: 检测到人员长时间停留，成功分配新座位区域.")
                    draw_styled_box(img, p_box[0], p_box[1], p_box[2], p_box[3], (255, 144, 30), f"Seat:{new_sid}")
        else:
            cid = next_candidate_id
            candidates[cid] = {'coords': p_box, 'first_coords': p_box, 'first_seen': current_time, 'last_seen': current_time}
            next_candidate_id += 1

    # ==========================================
    # 步骤 B2: 【物品】反向创建座位
    # ==========================================
    if use_reverse_init:
        unmatched_items = [p for i, p in enumerate(current_items) if i not in matched_item_indices]
        for item_box in unmatched_items:
            if use_anti_interference:
                if (item_box[0] < EDGE_MARGIN or item_box[1] < EDGE_MARGIN or 
                    item_box[2] > img_w - EDGE_MARGIN or item_box[3] > img_h - EDGE_MARGIN):
                    continue

            overlap = False
            for sid, s_data in seats.items():
                if is_item_connected_to_seat(item_box, s_data['coords'], opt):
                    seats[sid]['status'] = 'warning' 
                    overlap = True
                    break
            if overlap: continue

            best_ic_id = None
            best_iou = 0
            for ic_id, ic_data in item_candidates.items():
                iou = get_iou(item_box, ic_data['coords'])
                if iou > 0.3 and iou > best_iou: best_iou = iou; best_ic_id = ic_id
            
            if best_ic_id is not None:
                icid = best_ic_id
                item_candidates[icid]['last_seen'] = current_time
                if get_distance(item_box, item_candidates[icid]['first_coords']) > 20.0:
                    item_candidates[icid]['first_coords'] = item_box; item_candidates[icid]['first_seen'] = current_time; item_candidates[icid]['coords'] = item_box
                else:
                    item_candidates[icid]['coords'] = item_box
                    if current_time - item_candidates[icid]['first_seen'] > TIME_TO_CONFIRM_SEAT:
                        ix1, iy1, ix2, iy2 = item_box
                        w = ix2 - ix1; h = iy2 - iy1
                        sx1 = int(ix1 - w * 0.5); sx2 = int(ix2 + w * 0.5)
                        sy1 = int(iy1 + h * 0.5); sy2 = int(iy2 + h * 2.5) 
                        new_seat_box = (sx1, sy1, sx2, sy2)
                        
                        new_sid = next_seat_id
                        seats[new_sid] = {'coords': new_seat_box, 'last_seen_person': 0, 'status': 'warning', 'start_empty_time': current_time}
                        next_seat_id += 1
                        del item_candidates[icid]
                        # 【日志插桩】：反向建座触发
                        sys_logger.warning(f"Seat-{new_sid}: [反向建座] 检测到无主遗留物品，直接创建占位并触发警告.")
                        draw_styled_box(img, sx1, sy1, sx2, sy2, (0, 255, 255), f"Seat:{new_sid} Warn")
            else:
                icid = next_candidate_id
                item_candidates[icid] = {'coords': item_box, 'first_coords': item_box, 'first_seen': current_time, 'last_seen': current_time}
                next_candidate_id += 1

    # ==========================================
    # 步骤 C: 清理
    # ==========================================
    dead_c = [k for k,v in candidates.items() if current_time - v['last_seen'] > 1.0]
    for k in dead_c: del candidates[k]
    dead_ic = [k for k,v in item_candidates.items() if current_time - v['last_seen'] > 1.0]
    for k in dead_ic: del item_candidates[k]
    
    seats_to_del = [k for k,v in seats.items() if v.get('status') == 'delete_me']
    for k in seats_to_del: del seats[k]

    return img

def detect(save_img=False):
    init_seats() # 初始化所有状态
    source, weights, view_img, save_txt, imgsz, trace, colored_trk, save_bbox_dim, save_with_object_id= opt.source, opt.weights, opt.view_img, opt.save_txt, opt.img_size, not opt.no_trace, opt.colored_trk, opt.save_bbox_dim, opt.save_with_object_id
    save_img = not opt.nosave and not source.endswith('.txt')
    webcam = source.isnumeric() or source.endswith('.txt') or source.lower().startswith(
        ('rtsp://', 'rtmp://', 'http://', 'https://'))

    # Initialize SORT
    sort_tracker = Sort(max_age=5, min_hits=2, iou_threshold=0.2)

    # Directories and Logging
    save_dir = Path(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))
    (save_dir / 'labels' if save_txt or save_with_object_id else save_dir).mkdir(parents=True, exist_ok=True)
    set_logging()
    device = select_device(opt.device)
    half = device.type != 'cpu'

    # Load model
    model = attempt_load(weights, map_location=device)
    stride = int(model.stride.max())
    imgsz = check_img_size(imgsz, s=stride)
    if trace: model = TracedModel(model, device, opt.img_size)
    if half: model.half()

    # Dataloader
    vid_path, vid_writer = None, None
    if webcam:
        view_img = check_imshow()
        cudnn.benchmark = True
        dataset = LoadStreams(source, img_size=imgsz, stride=stride)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride)

    names = model.module.names if hasattr(model, 'module') else model.names
    
    if device.type != 'cpu':
        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))

    t0 = time.time()
    frame_count = 0 

    for path, img, im0s, vid_cap in dataset:
        
        frame_count += 1
        current_video_time = 0
        if vid_cap:
            fps = vid_cap.get(cv2.CAP_PROP_FPS)
            if fps == 0: fps = 30 
            current_video_time = frame_count / fps
        else:
            current_video_time = time.time()

        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()
        img /= 255.0
        if img.ndimension() == 3: img = img.unsqueeze(0)

        t1 = time_synchronized()
        pred = model(img, augment=opt.augment)[0]
        t2 = time_synchronized()
        pred = non_max_suppression(pred, opt.conf_thres, opt.iou_thres, classes=opt.classes, agnostic=opt.agnostic_nms)
        t3 = time_synchronized()

        for i, det in enumerate(pred):
            if webcam:
                p, s, im0, frame = path[i], '%g: ' % i, im0s[i].copy(), dataset.count
            else:
                p, s, im0, frame = path, '', im0s, getattr(dataset, 'frame', 0)

            p = Path(p)
            save_path = str(save_dir / p.name)
            txt_path = str(save_dir / 'labels' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')
            
            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                for c in det[:, -1].unique():
                    n = (det[:, -1] == c).sum()
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "

                dets_to_sort = np.empty((0,6))
                for x1,y1,x2,y2,conf,detclass in det.cpu().detach().numpy():
                    dets_to_sort = np.vstack((dets_to_sort, np.array([x1, y1, x2, y2, conf, detclass])))
                
                tracked_dets = sort_tracker.update(dets_to_sort)

                if len(tracked_dets)>0:
                    bbox_xyxy = tracked_dets[:,:4]
                    identities = tracked_dets[:, 8]
                    categories = tracked_dets[:, 4]
                    
                    # 【传递 opt】
                    draw_boxes(im0, bbox_xyxy, identities, categories, names, save_with_object_id, txt_path, current_time=current_video_time, opt=opt)
                else:
                    draw_boxes(im0, np.empty((0, 4)), None, None, names, save_with_object_id, txt_path, current_time=current_video_time, opt=opt)
            else:
                sort_tracker.update()
                draw_boxes(im0, np.empty((0, 4)), None, None, names, save_with_object_id, txt_path, current_time=current_video_time, opt=opt)

            print(f'{s}Done. ({(1E3 * (t2 - t1)):.1f}ms) Inference')

            if view_img:
                cv2.imshow(str(p), im0)
                if cv2.waitKey(1) == ord('q'):
                    cv2.destroyAllWindows()
                    raise StopIteration

            if save_img:
                if dataset.mode == 'image':
                    cv2.imwrite(save_path, im0)
                else:
                    if vid_path != save_path:
                        vid_path = save_path
                        if isinstance(vid_writer, cv2.VideoWriter): vid_writer.release()
                        if vid_cap:
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                            save_path += '.mp4'
                        vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    vid_writer.write(im0)

    print(f'Done. ({time.time() - t0:.3f}s)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='yolov7.pt', help='model.pt path(s)')
    parser.add_argument('--download', action='store_true', help='download model weights automatically')
    parser.add_argument('--no-download', dest='download', action='store_false',help='not download model weights if already exist')
    parser.add_argument('--source', type=str, default='inference/images', help='source')  # file/folder, 0 for webcam
    parser.add_argument('--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='IOU threshold for NMS')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--view-img', action='store_true', help='display results')
    parser.add_argument('--save-txt', action='store_true', help='save results to *.txt')
    parser.add_argument('--save-conf', action='store_true', help='save confidences in --save-txt labels')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --class 0, or --class 0 2 3')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--project', default='runs/detect', help='save results to project/name')
    parser.add_argument('--name', default='object_tracking', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--no-trace', action='store_true', help='don`t trace model')
    parser.add_argument('--colored-trk', action='store_true', help='assign different color to every track')
    parser.add_argument('--save-bbox-dim', action='store_true', help='save bounding box dimensions with --save-txt tracks')
    parser.add_argument('--save-with-object-id', action='store_true', help='save results with object id to *.txt')

    # ==========================================
    # 【新增】消融实验专属开关 (Ablation Study Flags)
    # ==========================================
    parser.add_argument('--use-spatial-match', action='store_true', help='启用: 空间扩大搜索匹配')
    parser.add_argument('--use-memory', action='store_true', help='启用: 时序记忆兜底')
    parser.add_argument('--use-reverse-init', action='store_true', help='启用: 物品反向建座')
    parser.add_argument('--use-anti-interference', action='store_true', help='启用: 边缘过滤与防劫持')

    parser.set_defaults(download=True)
    opt = parser.parse_args()
    
    if opt.download and not os.path.exists(''.join(opt.weights)):
        print('Model weights not found. Attempting to download now...')
        download('./')

    with torch.no_grad():
        if opt.update:  # update all models (to fix SourceChangeWarning)
            for opt.weights in ['yolov7.pt']:
                detect()
                strip_optimizer(opt.weights)
        else:
            detect()