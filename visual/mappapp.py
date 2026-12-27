# visual/mappapp.py (상단)
import logging
import threading
import time
from queue import Empty, Queue

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib import pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import contextily as ctx

from xref.utils.coordinate_utils import convert_coordinates
from core.standards import DEFAULT_CLASS, STATION_KINDS, class_names, load_standard
from gis.osm import OsmUnavailableError
from gis.station_check import BAD, summary_lines
from local.localentry import check_sites, run_main_process

logger = logging.getLogger(__name__)


def _setup_korean_font():
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if any(f.name == name for f in fm.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


_setup_korean_font()

AUTO = "자동"
KINDS_PER_ROW = 8


def _check(request, required=True):
    start, end, options = request
    try:
        return check_sites(start, end, **options)
    except OsmUnavailableError:
        if required:
            raise
        return None


def _sites_text(sites) -> str:
    return "\n\n".join("\n  ".join(summary_lines(s)) for s in sites)


class MapVisualizer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.end_scatter = None
        self.start_scatter = None
        self.vias = []            # 지정 정거장 (EPSG:3857). 지나는 순서대로
        self.via_scatter = None
        self.via_labels = []
        self.dragging_target = None
        self.dragging_index = None
        self.points = []   # 리스트로 초기화
        self.title("지도 맵")
        self.geometry("1200x1000")


        self.fig, self.ax = plt.subplots(figsize=(8, 6))

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        # 조작줄과 도구 모음을 먼저 배치해야 지도가 커도 창 밖으로 밀려나지 않는다
        control = ttk.Frame(self)
        control.pack(side=tk.BOTTOM, fill=tk.X, pady=5)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 이벤트 등록
        self.canvas.mpl_connect('pick_event', self.on_pick)
        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_drag)
        self.canvas.mpl_connect('button_release_event', self.on_release)


        self._run_button = ttk.Button(control, text="실행", command=self.run)
        self._run_button.pack(side=tk.LEFT, padx=5)
        self._check_button = ttk.Button(control, text="부지 점검", command=self.check)
        self._check_button.pack(side=tk.LEFT)

        # 노선 등급. 대안은 모두 고른 등급의 기준으로 만든다
        self._classes = {f"{name} ({load_standard(name).speed}km/h)": name
                         for name in class_names()}
        self._class_box = ttk.Combobox(control, state="readonly", values=list(self._classes))
        self._class_box.current(class_names().index(DEFAULT_CLASS))
        self._class_box.pack(side=tk.LEFT, padx=5)

        # 설계 조건. 등급을 고르면 그 기본값이 들어가고 바꿀 수 있다
        self._options = {}
        for key, label in (("station_count", "정거장 수(시종점 포함)"),
                           ("platform_length", "승강장 길이(m)"), ("max_grade", "최급기울기(‰)")):
            ttk.Label(control, text=label).pack(side=tk.LEFT, padx=(10, 2))
            self._options[key] = tk.StringVar()
            ttk.Entry(control, textvariable=self._options[key], width=6).pack(side=tk.LEFT)
        self._class_box.bind("<<ComboboxSelected>>", self._fill_options)
        self._fill_options()

        # 지정 정거장. 켜 두면 지도를 누를 때마다 지나는 순서대로 더한다
        self._adding = tk.BooleanVar(value=False)
        ttk.Checkbutton(control, text="지도에서 정거장 지정", variable=self._adding).pack(
            side=tk.LEFT, padx=(10, 2))
        ttk.Button(control, text="지정 지우기", command=self.clear_vias).pack(side=tk.LEFT)

        # 정거장 형식: 시점, 지정 정거장, 종점 순
        self._kind_row = ttk.Frame(self)
        self._kind_row.pack(side=tk.BOTTOM, fill=tk.X, before=self.canvas.get_tk_widget())
        self._end_kinds = [tk.StringVar(value=AUTO), tk.StringVar(value=AUTO)]
        self._via_kinds = []
        self._show_kinds()

        #초기 포인트 지정
        self.start = 14135232.111179,4518422.053022 #서울
        self.end = 14149229.343401,4506939.479597 #수서

        xs = [self.start[0], self.end[0]]
        ys = [self.start[1], self.end[1]]
        margin_x = (max(xs) - min(xs)) * 0.15 or 500
        margin_y = (max(ys) - min(ys)) * 0.15 or 500
        self.ax.set_xlim(min(xs) - margin_x, max(xs) + margin_x)
        self.ax.set_ylim(min(ys) - margin_y, max(ys) + margin_y)

        self.update_plot("초기화")

    def _fill_options(self, _event=None):
        standard = load_standard(self._classes[self._class_box.get()])
        station = standard.costs.station
        self._options["station_count"].set(str(station.count))
        self._options["platform_length"].set(f"{station.platform_length:g}")
        self._options["max_grade"].set(f"{standard.max_grade * 1000:g}")
        self._raise_station_count()

    def _show_kinds(self):
        """정거장마다 형식을 고르는 상자를 다시 놓는다."""
        for widget in self._kind_row.winfo_children():
            widget.destroy()
        ttk.Label(self._kind_row, text="정거장 형식").grid(row=0, column=0, padx=5)
        first, last = self._end_kinds
        names = ["시점", *(f"지정 {k}" for k in range(1, len(self._via_kinds) + 1)), "종점"]
        for i, (name, var) in enumerate(zip(names, (first, *self._via_kinds, last))):
            row, column = divmod(i, KINDS_PER_ROW)
            cell = ttk.Frame(self._kind_row)
            cell.grid(row=row, column=column + 1, padx=4, pady=1, sticky=tk.W)
            ttk.Label(cell, text=name).pack(side=tk.LEFT)
            ttk.Combobox(cell, state="readonly", width=5, textvariable=var,
                         values=[AUTO, *STATION_KINDS]).pack(side=tk.LEFT, padx=2)

    def _raise_station_count(self):
        """정거장 수를 시종점과 지정 정거장을 합한 수 이상으로 맞춘다."""
        count = self._options["station_count"]
        if count.get().strip().isdigit() and int(count.get()) < len(self.vias) + 2:
            count.set(str(len(self.vias) + 2))

    def on_press(self, event):
        """지정 모드에서 빈 곳을 누르면 정거장을 더한다. 지도 이동/확대 중에는 무시한다."""
        if (not self._adding.get() or event.button != 1 or event.xdata is None
                or self.toolbar.mode or self.dragging_index is not None):
            return
        self.vias.append((event.xdata, event.ydata))
        self._via_kinds.append(tk.StringVar(value=AUTO))
        self._show_kinds()
        self._raise_station_count()
        self._redraw_partial()

    def clear_vias(self):
        count = self._options["station_count"]
        if count.get().strip() == str(len(self.vias) + 2):     # 지정한 만큼만 두던 중
            standard = load_standard(self._classes[self._class_box.get()])
            count.set(str(standard.costs.station.count))
        self.vias.clear()
        self._via_kinds.clear()
        self._show_kinds()
        self._redraw_partial()

    def _read_options(self) -> dict:
        """입력란의 값. 비었으면 등급의 기본값(None). 숫자가 아니면 ValueError."""
        text = {key: var.get().strip() for key, var in self._options.items()}
        kinds = {"station_count": int, "platform_length": float, "max_grade": float}
        return {key: kinds[key](v) if v else None for key, v in text.items()}

    def _read_request(self):
        """(시점, 종점, 설계 조건). 입력이 잘못되었으면 알리고 None. 위젯은 메인 스레드에서만 읽는다."""
        if not (self.start and self.end):
            messagebox.showwarning("경고", "시작점과 끝점을 먼저 선택하세요!")
            return None
        try:
            options = self._read_options()
        except ValueError:
            messagebox.showwarning("경고", "정거장 수는 정수, 승강장 길이와 최급기울기는 숫자로 입력하세요!")
            return None
        start, end, *vias = [(lat, lon) for lon, lat in (
            convert_coordinates(p, 3857, 4326) for p in (self.start, self.end, *self.vias))]
        first, last = self._end_kinds
        kinds = [None if v.get() == AUTO else v.get() for v in (first, *self._via_kinds, last)]
        return start, end, {"line_class": self._classes[self._class_box.get()], "vias": vias,
                            "station_kinds": kinds, **options}

    def check(self):
        """정거장 부지만 점검한다."""
        request = self._read_request()
        if request:
            self._background(lambda: _check(request), self._show_check)

    def _show_check(self, sites):
        messagebox.showinfo("정거장 부지 점검", _sites_text(sites))

    def run(self):
        """부지를 점검한 뒤 탐색한다. 정거장을 둘 수 없는 자리가 있으면 먼저 묻는다."""
        request = self._read_request()
        if not request:
            return

        def checked(sites):
            bad = [s for s in sites or [] if s["verdict"] == BAD]
            if bad and not messagebox.askyesno(
                    "정거장 부지 점검", f"{_sites_text(bad)}\n\n그대로 계산할까요?"):
                return
            start, end, options = request
            self._background(
                lambda: run_main_process(start, end, n_candidates=30, n_generations=50,
                                         top_n=10, chain=25, **options),
                lambda _: messagebox.showinfo("정보", "모든 작업이 성공적으로 완료됐습니다."))

        # OSM 자료 없이도 지형만으로 계산할 수 있다
        self._background(lambda: _check(request, required=False), checked)

    def _background(self, work, done):
        """work 를 다른 스레드에서 돌리고, 끝나면 메인 스레드에서 done(결과)을 부른다."""
        self._set_busy(True)
        self._result_queue = Queue()

        def worker():
            try:
                self._result_queue.put((work(), None))
            except Exception as e:
                logger.exception("실행 실패")
                self._result_queue.put((None, e))

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, self._poll_result, done)

    def _poll_result(self, done):
        try:
            result, error = self._result_queue.get_nowait()
        except Empty:
            self.after(100, self._poll_result, done)
            return

        self._set_busy(False)
        if error is None:
            done(result)
        else:
            messagebox.showerror("실행 실패", str(error))

    def _set_busy(self, busy: bool):
        if hasattr(self, "_run_button"):
            for button in (self._run_button, self._check_button):
                button.config(state=tk.DISABLED if busy else tk.NORMAL)

    def on_pick(self, event):
        # 시작점인지 확인
        if event.artist == self.start_scatter:
            self.dragging_target = "start"
            self.dragging_index = event.ind[0]
            print(f'시작 좌표 : {self.start[0]},{self.start[1]}')# 항상 0
            return

        if event.artist == self.via_scatter:
            self.dragging_target = "via"
            self.dragging_index = event.ind[0]
            return

        # 끝점인지 확인
        if event.artist == self.end_scatter:
            self.dragging_target = "end"
            self.dragging_index = event.ind[0]  # 항상 0
            print(f'끝 좌표 : {self.end[0]},{self.end[1]}')  # 항상 0
            return

    def on_drag(self, event):
        if self.dragging_index is None:
            return
        now = time.monotonic()
        if now - getattr(self, "_last_drag", 0) < 0.03:  # 30ms
            return
        self._last_drag = now
        self._drag_pi(event)

    def _drag_pi(self, event):
        """PI 드래그 중 (지도 갱신 생략)"""
        if self.dragging_index is None:
            return
        if event.xdata is None or event.ydata is None:
            return
        # 좌표 갱신
        if self.dragging_target == "start":
            self.start = (event.xdata, event.ydata)
        elif self.dragging_target == "end":
            self.end = (event.xdata, event.ydata)
        elif self.dragging_target == "via":
            self.vias[self.dragging_index] = (event.xdata, event.ydata)

        # 지도 제외 부분 갱신
        self._redraw_partial()

    def _redraw_partial(self):
        # 줌/이동 유지
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()

        # 잔상 제거: PI scatter + midpoint scatter + 세그먼트 선들 제거
        if self.start_scatter:
            self.start_scatter.remove()
            self.start_scatter = None
        if self.end_scatter:
            self.end_scatter.remove()
            self.end_scatter = None
        for artist in (self.via_scatter, *self.via_labels):
            if artist:
                artist.remove()
        self.via_scatter, self.via_labels = None, []

        # 다시 그림 (지도는 건드리지 않음)
        self._draw_segments()

        # 축 복원
        self.ax.set_xlim(xlim)
        self.ax.set_ylim(ylim)

        self.canvas.draw_idle()

    def on_release(self, event):
        if self.dragging_index is None:
            return

        # 줌/이동 상태 저장
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()

        # 전체 갱신 (지도 포함)
        self.update_plot("드래그 종료")

        # 확대/이동 복원
        self.ax.set_xlim(xlim)
        self.ax.set_ylim(ylim)
        self.canvas.draw_idle()

        # 상태 초기화
        self.dragging_index = None

    def update_plot(self, title="SegmentCollection",
                    force_xlim=None, force_ylim=None, zoom=None):
        """전체 다시 그림 — 지도 로딩은 _draw_map_basemap 한 번만."""
        self.ax.clear()
        self.ax.set_title(title)
        self._draw_segments()
        self._draw_map_basemap(zoom=zoom, force_xlim=force_xlim, force_ylim=force_ylim)
        # update_map_zoom() 호출 제거 (중복)
        self.canvas.draw_idle()

    def _draw_map_basemap(self, zoom=None, force_xlim=None, force_ylim=None):
        if not (self.start and self.end):
            logger.warning("start/end 미설정 — 베이스맵 생략")
            return

        xs = [self.start[0], self.end[0]]
        ys = [self.start[1], self.end[1]]
        margin_x = (max(xs) - min(xs)) * 0.15 or 500
        margin_y = (max(ys) - min(ys)) * 0.15 or 500

        if force_xlim is not None and force_ylim is not None:
            self.ax.set_xlim(force_xlim)
            self.ax.set_ylim(force_ylim)
        else:
            self.ax.set_xlim(min(xs) - margin_x, max(xs) + margin_x)
            self.ax.set_ylim(min(ys) - margin_y, max(ys) + margin_y)

        self.ax.set_aspect("equal", adjustable="datalim")

        if zoom is None:
            dx = self.ax.get_xlim()[1] - self.ax.get_xlim()[0]
            dy = self.ax.get_ylim()[1] - self.ax.get_ylim()[0]
            zoom = int(np.clip(18 - np.log2(max(dx, dy) / 500), 5, 18))
        else:
            zoom = int(np.clip(zoom, 5, 18))

        try:
            ctx.add_basemap(
                self.ax,
                crs="EPSG:3857",
                source=ctx.providers.OpenStreetMap.Mapnik,
                zoom=zoom,
            )
        except Exception as e:
            logger.warning("베이스맵 로드 실패: %s (zoom=%s)", e, zoom)

    def save_lim(self):
        # 현재 확대/이동 상태 저장
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        return xlim, ylim

    def restore_lim(self, xlim, ylim):
        # 축 상태 복원
        self.ax.set_xlim(xlim)
        self.ax.set_ylim(ylim)

    def _draw_segments(self):
        """세그먼트 + PI + 텍스트"""
        x, y = self.start
        self.start_scatter = self.ax.scatter(x, y, color='red', marker='x', s=60,
                                          zorder=6, picker=5)
        x, y = self.end
        self.end_scatter = self.ax.scatter(x, y, color='blue', marker='x', s=60,
                                             zorder=6, picker=5)

        self.via_scatter, self.via_labels = None, []
        if self.vias:
            self.via_scatter = self.ax.scatter(*zip(*self.vias), color='white', edgecolors='black',
                                               linewidths=2, s=160, zorder=6, picker=5)
            self.via_labels = [self.ax.text(*v, str(k), ha='center', va='center', zorder=7)
                               for k, v in enumerate(self.vias, start=1)]

        self.ax.set_aspect('equal', adjustable='datalim')
        self.ax.grid(False)

    def update_map_zoom(self):
        """현재 뷰 범위 기반으로 지도 타일만 다시 로드."""
        try:
            xlim = self.ax.get_xlim()
            ylim = self.ax.get_ylim()
            dx = xlim[1] - xlim[0]
            dy = ylim[1] - ylim[0]
            zoom = int(np.clip(18 - np.log2(max(dx, dy) / 500), 5, 18))

            for im in list(self.ax.images):
                im.remove()

            ctx.add_basemap(
                self.ax, crs="EPSG:3857",
                source=ctx.providers.OpenStreetMap.Mapnik, zoom=zoom,
            )
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
            self.canvas.draw_idle()
            logger.debug("지도 갱신 완료 zoom=%s", zoom)
        except Exception as e:
            logger.exception("지도 갱신 실패")
            messagebox.showerror("지도 갱신 실패", str(e))
