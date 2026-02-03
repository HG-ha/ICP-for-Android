"""
ICP备案查询 - 内置模型 + 自动加载
"""
import sys
import traceback
import io
import asyncio

import toga
from toga.style import Pack
from toga.style.pack import COLUMN, ROW, CENTER, BOLD


# 配色
class C:
    BG = "#1a1a2e"
    CARD = "#16213e"
    INPUT = "#0f3460"
    PRIMARY = "#e94560"
    TEXT = "#eaeaea"
    MUTED = "#7f8c8d"
    SUCCESS = "#00d9a5"
    WARNING = "#f39c12"


class ICPApp(toga.App):

    # 查询类型
    QUERY_TYPES = {
        "网站域名": "web",
        "APP": "app",
        "小程序": "mapp",
        "快应用": "kapp",
    }

    def startup(self):
        self.icp_service = None
        self.models_loaded = False
        self.logs = []
        self._querying = False

        # 主容器
        main = toga.Box(style=Pack(
            direction=COLUMN,
            background_color=C.BG,
            padding=20,
            flex=1,
        ))

        # 标题
        main.add(toga.Label(
            "ICP 备案查询",
            style=Pack(
                font_size=24,
                font_weight=BOLD,
                color=C.TEXT,
                padding_bottom=5,
            )
        ))

        main.add(toga.Label(
            "ONNX 智能验证码识别",
            style=Pack(
                font_size=12,
                color=C.MUTED,
                padding_bottom=20,
            )
        ))

        # 状态
        self.status_label = toga.Label(
            "● 正在加载...",
            style=Pack(
                font_size=14,
                color=C.WARNING,
                padding_bottom=15,
            )
        )
        main.add(self.status_label)

        # 查询类型选择
        type_row = toga.Box(style=Pack(direction=ROW, padding_bottom=10))
        type_row.add(toga.Label(
            "类型:",
            style=Pack(color=C.MUTED, padding_right=10, padding_top=8)
        ))
        self.type_select = toga.Selection(
            items=list(self.QUERY_TYPES.keys()),
            style=Pack(flex=1, background_color=C.INPUT, color=C.TEXT)
        )
        type_row.add(self.type_select)
        main.add(type_row)

        # 输入框
        self.input = toga.TextInput(
            placeholder="输入域名或名称",
            style=Pack(
                padding=12,
                background_color=C.INPUT,
                color=C.TEXT,
                flex=1,
            )
        )
        main.add(self.input)

        main.add(toga.Box(style=Pack(height=10)))

        # 查询按钮
        self.query_btn = toga.Button(
            "查 询",
            on_press=self.do_query,
            enabled=False,
            style=Pack(
                padding=15,
                background_color=C.CARD,
                color=C.MUTED,
                font_weight=BOLD,
                font_size=16,
            )
        )
        main.add(self.query_btn)

        main.add(toga.Box(style=Pack(height=20)))

        # 识别预览区
        main.add(toga.Label(
            "识别预览",
            style=Pack(font_size=12, color=C.MUTED, padding_bottom=8)
        ))

        preview_box = toga.Box(style=Pack(
            direction=COLUMN,
            background_color=C.CARD,
            padding=10,
            flex=1,
        ))

        # 大图预览
        self.debug_image = toga.ImageView(
            style=Pack(height=100, flex=1, background_color=C.INPUT)
        )
        preview_box.add(self.debug_image)

        preview_box.add(toga.Box(style=Pack(height=8)))

        # 小图预览行
        small_row = toga.Box(style=Pack(direction=ROW, flex=1))
        small_row.add(toga.Label(
            "目标:",
            style=Pack(font_size=11, color=C.MUTED, padding_right=8)
        ))
        self.debug_small = toga.ImageView(
            style=Pack(height=36, flex=1, background_color=C.INPUT)
        )
        small_row.add(self.debug_small)
        preview_box.add(small_row)

        # 识别进度
        self.progress_label = toga.Label(
            "",
            style=Pack(
                font_size=11,
                color=C.SUCCESS,
                padding_top=8,
            )
        )
        preview_box.add(self.progress_label)

        main.add(preview_box)

        main.add(toga.Box(style=Pack(height=15)))

        # 日志
        log_header = toga.Box(style=Pack(direction=ROW, padding_bottom=8))
        log_header.add(toga.Label(
            "日志",
            style=Pack(font_size=12, color=C.MUTED, flex=1)
        ))
        log_header.add(toga.Button(
            "清空",
            on_press=self.clear_log,
            style=Pack(
                padding_left=15,
                padding_right=15,
                padding_top=5,
                padding_bottom=5,
                font_size=11,
                background_color=C.CARD,
                color=C.MUTED,
            )
        ))
        main.add(log_header)

        self.log_box = toga.MultilineTextInput(
            readonly=True,
            style=Pack(
                height=100,
                flex=1,
                background_color=C.CARD,
                color=C.SUCCESS,
                font_size=11,
            )
        )
        main.add(self.log_box)

        main.add(toga.Box(style=Pack(height=15)))

        # 结果卡片
        result_card = toga.Box(style=Pack(
            direction=COLUMN,
            background_color=C.CARD,
            padding=12,
        ))
        result_card.add(toga.Label(
            "查询结果",
            style=Pack(font_size=12, color=C.MUTED, padding_bottom=10)
        ))
        
        # 动态结果容器
        self.result_box = toga.Box(style=Pack(direction=COLUMN))
        self.result_box.add(toga.Label(
            "暂无数据",
            style=Pack(color=C.MUTED, font_size=13)
        ))
        result_card.add(self.result_box)
        main.add(result_card)

        main.add(toga.Box(style=Pack(height=20, flex=1)))

        # 滚动
        scroll = toga.ScrollContainer(
            content=main,
            horizontal=False,
            style=Pack(flex=1, background_color=C.BG)
        )

        self.main_window = toga.MainWindow(title=self.formal_name)
        self.main_window.content = scroll
        self.main_window.show()

        # 启动后自动加载模型
        self.add_background_task(self._auto_load)

    async def _auto_load(self, app):
        """启动时自动加载模型"""
        try:
            self.log("初始化服务...")
            await asyncio.sleep(0.1)
            
            from app.icp_service import ICPService, logger
            
            orig = logger._log
            def hook(lv, msg):
                orig(lv, msg)
                self.log(msg)
            logger._log = hook
            
            self.icp_service = ICPService()
            self.log(f"模型目录: {self.icp_service.models_dir}")
            await asyncio.sleep(0.05)
            
            status = self.icp_service.check_models_exist()
            self.log(f"ibig: {status.get('ibig')}, isma: {status.get('isma')}")
            
            if not status.get("all"):
                self.set_status("模型文件缺失", "error")
                self.log("错误: 模型文件不存在")
                return
            
            self.log("加载模型中...")
            self.set_status("加载模型...", "loading")
            await asyncio.sleep(0.05)
            
            # 直接加载（Android Java 调用必须在主线程）
            ok, msg = self.icp_service.load_models()
            
            if ok:
                self.models_loaded = True
                self.log("模型加载完成")
                self.set_status("就绪", "success")
                self.query_btn.enabled = True
                self.query_btn.style.background_color = C.PRIMARY
                self.query_btn.style.color = C.TEXT
            else:
                self.log(f"加载失败: {msg}")
                self.set_status("加载失败", "error")
                
        except Exception as e:
            self.log(f"初始化异常: {e}")
            self.log(traceback.format_exc())
            self.set_status("初始化失败", "error")

    def log(self, msg):
        import datetime
        t = datetime.datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{t}] {msg}")
        if len(self.logs) > 50:
            self.logs = self.logs[-50:]
        self.log_box.value = "\n".join(self.logs)

    def set_status(self, msg, state="default"):
        colors = {
            "default": C.MUTED,
            "loading": C.WARNING,
            "success": C.SUCCESS,
            "error": C.PRIMARY,
        }
        self.status_label.text = f"● {msg}"
        self.status_label.style.color = colors.get(state, C.MUTED)

    def set_progress(self, msg):
        self.progress_label.text = msg

    def clear_log(self, w):
        self.logs = []
        self.log_box.value = ""

    def update_result_view(self, result):
        """更新结果视图"""
        # 清空旧内容
        for child in list(self.result_box.children):
            self.result_box.remove(child)
        
        if not result:
            self.result_box.add(toga.Label("未查询到备案信息", style=Pack(color=C.MUTED, font_size=13)))
            return
        
        # 解析数据
        if isinstance(result, dict) and "params" in result:
            data_list = result.get("params", {}).get("list", [])
        else:
            data_list = result if isinstance(result, list) else result.get("list", [])
        
        if not data_list:
            self.result_box.add(toga.Label("未查询到备案信息", style=Pack(color=C.MUTED, font_size=13)))
            return
        
        for idx, item in enumerate(data_list):
            if idx > 0:
                self.result_box.add(toga.Box(style=Pack(height=1, background_color=C.INPUT, padding_top=10, padding_bottom=10)))
            
            self._add_info_row("主办单位", item.get('unitName', 'N/A'))
            self._add_info_row("单位性质", item.get('natureName', 'N/A'))
            
            main_lic = item.get('mainLicence', 'N/A')
            serv_lic = item.get('serviceLicence', 'N/A')
            lic = serv_lic if serv_lic and serv_lic != 'N/A' else main_lic
            self._add_info_row("备案号", lic, color=C.SUCCESS)
            
            self._add_info_row("网站名称", item.get('serviceName', 'N/A'))
            self._add_info_row("审核时间", item.get('updateRecordTime', 'N/A'))

    def _add_info_row(self, label, value, color=C.TEXT):
        """添加一行信息"""
        row = toga.Box(style=Pack(direction=COLUMN, padding_bottom=6))
        row.add(toga.Label(label, style=Pack(color=C.MUTED, font_size=11)))
        row.add(toga.Label(str(value), style=Pack(color=color, font_size=14, font_weight=BOLD)))
        self.result_box.add(row)

    def show_result_message(self, msg, is_error=False):
        """显示单条消息"""
        for child in list(self.result_box.children):
            self.result_box.remove(child)
        color = C.PRIMARY if is_error else C.MUTED
        self.result_box.add(toga.Label(msg, style=Pack(color=color, font_size=13)))

    def pil_to_toga(self, img):
        try:
            buf = io.BytesIO()
            img.save(buf, format='PNG')
            buf.seek(0)
            return toga.Image(data=buf.getvalue())
        except:
            return None

    def do_query(self, w):
        if self._querying:
            return
            
        q = self.input.value.strip()
        if not q:
            self.show_result_message("请输入查询内容")
            return
        
        self._querying = True
        self._q = q
        # 获取查询类型
        type_name = self.type_select.value
        self._q_type = self.QUERY_TYPES.get(type_name, "web")
        
        self.set_status(f"查询 {q} ({type_name})", "loading")
        self.set_progress("")
        self.query_btn.enabled = False
        self.query_btn.style.background_color = C.CARD
        self.query_btn.style.color = C.MUTED
        self.log(f"查询: {q} 类型: {type_name}")
        self.add_background_task(self._query)

    async def _query(self, app):
        try:
            # 1. 获取验证码
            self.set_progress("获取验证码...")
            self.log("获取验证码")
            
            cap = await self.icp_service.get_captcha_images()
            
            if not cap:
                self.log("验证码获取失败")
                self.show_result_message("验证码获取失败", is_error=True)
                self.set_status("失败", "error")
                self.set_progress("获取失败")
                return
            
            big, small, uuid, key, uid = cap
            self.log("验证码获取成功")
            self.set_progress("验证码已获取")
            
            # 显示原始验证码
            try:
                self.debug_image.image = self.pil_to_toga(big)
                self.debug_small.image = self.pil_to_toga(small)
            except:
                pass
            
            await asyncio.sleep(0.05)
            
            # 2. 识别验证码
            self.set_progress("识别中...")
            self.log("识别验证码...")
            await asyncio.sleep(0.05)
            
            points = await self.icp_service.solve_captcha(big, small)
            
            # 显示识别结果
            try:
                db = self.icp_service.get_debug_image()
                if db:
                    self.debug_image.image = self.pil_to_toga(db)
                ds = self.icp_service.get_debug_small_image()
                if ds:
                    self.debug_small.image = self.pil_to_toga(ds)
            except:
                pass
            
            if not points:
                self.log("识别失败")
                self.show_result_message("验证码识别失败", is_error=True)
                self.set_status("识别失败", "error")
                self.set_progress("识别失败")
                return
            
            pts_str = " → ".join([f"({p['x']},{p['y']})" for p in points])
            self.log(f"识别完成: {pts_str}")
            self.set_progress(f"已识别 {len(points)} 个点")
            
            await asyncio.sleep(0.05)
            
            # 3. 验证
            self.set_progress("验证中...")
            self.log("提交验证")
            
            ok, sign = await self.icp_service.verify_captcha(uuid, key, uid, points)
            
            if not ok:
                self.log("验证失败")
                self.show_result_message("验证失败，请重试", is_error=True)
                self.set_status("验证失败", "error")
                self.set_progress("验证失败")
                return
            
            self.log("验证通过")
            self.set_progress("验证通过")
            
            await asyncio.sleep(0.05)
            
            # 4. 查询
            self.set_progress("查询备案...")
            self.log("查询备案信息")
            
            result = await self.icp_service.query_icp(self._q_type, self._q)
            
            if result:
                self.log("查询成功")
                self.update_result_view(result)
                self.set_status("完成", "success")
                self.set_progress("查询完成")
            else:
                self.log("无结果")
                self.update_result_view(None)
                self.set_status("无结果", "loading")
                self.set_progress("无结果")
                
        except Exception as e:
            self.log(f"异常: {e}")
            self.log(traceback.format_exc())
            self.show_result_message(f"异常: {e}", is_error=True)
            self.set_status("异常", "error")
            self.set_progress("发生异常")
        finally:
            self._querying = False
            self.query_btn.enabled = True
            self.query_btn.style.background_color = C.PRIMARY
            self.query_btn.style.color = C.TEXT


def main():
    return ICPApp(
        formal_name="ICP备案查询",
        app_id="org.example.icpquery",
        app_name="icp_query",
    )


if __name__ == "__main__":
    main().main_loop()
