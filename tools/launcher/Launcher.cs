// Центр управления проектом (Windows Forms, .NET Framework 4.x).
// Собирается встроенным компилятором C#: scripts/build_launcher.py -> dist/detect_wheels.exe
//   «Детекция»   — видео из data\raw_videos, параметры прогона, оценка времени,
//                  запуск detect_wheels.py, прогресс %, «Остановить» с частичным сохранением;
//   «Разметка»   — сколько кадров размечено (по спискам), создание черновиков моделью
//                  (predraft_labels.py) и запуск аннотатора (annotate.py);
//   «Дообучение» — проверка разметки, сборка датасета, обучение модели, оценка на val/test,
//                  «сделать основной моделью».
// Сверху — сводка проекта (scripts/project_info.py) и кнопка «Обновить».
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace HeliWheels
{
    internal static class Program
    {
        [STAThread]
        private static void Main(string[] args)
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            string root = FindRoot();
            if (root == null)
            {
                MessageBox.Show(
                    "Не найдена папка проекта (scripts\\detect_wheels.py).\n" +
                    "Положите detect_wheels.exe в папку проекта (рядом с папкой scripts).",
                    "Центр управления проектом", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            // служебный самоконтроль без показа окна:
            //   detect_wheels.exe --selftest report.txt   (код возврата 0 — все проверки прошли)
            if (args.Length >= 1 && args[0] == "--selftest")
            {
                Environment.Exit(MainForm.SelfTest(root, args.Length > 1 ? args[1] : null));
            }
            Application.Run(new MainForm(root));
        }

        private static string FindRoot()
        {
            string dir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            for (int i = 0; i < 6 && !string.IsNullOrEmpty(dir); i++)
            {
                if (File.Exists(Path.Combine(Path.Combine(Path.Combine(dir, "scripts"), "detect_wheels.py"))))
                    return dir;
                DirectoryInfo parent = Directory.GetParent(dir);
                dir = parent == null ? null : parent.FullName;
            }
            return null;
        }
    }

    internal sealed class MainForm : Form
    {
        private static readonly string[] VideoExts = { ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv" };
        private static readonly Regex ProgressRe = new Regex(@"\[(\d+)%\]", RegexOptions.Compiled);
        private static readonly Regex EstimateRe = new Regex(@"Оценка\s*:\s*~([0-9.,]+)\s*мин\s*\(([^)]+)\)", RegexOptions.Compiled);
        private static readonly Regex ValRe = new Regex(@"mAP50=([0-9.]+),\s*mAP50-95=([0-9.]+)", RegexOptions.Compiled);
        private static readonly Regex F1Re = new Regex(@"Precision\s+([0-9.]+)\s*\|\s*Recall\s+([0-9.]+)\s*\|\s*F1\s+([0-9.]+)", RegexOptions.Compiled);

        // Значения по умолчанию — должны совпадать с detect_wheels.py (проверяется test_detect_core.py).
        private const double DefConf = 0.05;
        private const double DefIou = 0.5;
        private const int DefImgsz = 640;
        private const int DefMinTrackFrames = 12;
        private const double DefMinTrackConf = 0.50;
        private const double DefStrongConf = 0.75;
        private const int DefMaxGap = 15;
        private const int DefMaxFrames = 0;

        private readonly string root;
        private readonly string rawDir;
        private readonly string framesDir;
        private readonly string pythonExe;
        private readonly string stopFlag;
        private readonly List<string> videoPaths = new List<string>();

        // общий заголовок и вкладки
        private Label lblSummary;
        private Button btnRefresh;
        private TabControl tabs;

        // ---- вкладка «Детекция» ----
        private ComboBox cmbModel, cmbVideos;
        private Button btnRefreshVideos, btnAdd, btnStart, btnStop, btnOpen;
        private GroupBox grpParams;
        private CheckBox chkTta, chkNoVideo;
        private TextBox txtConf, txtIou, txtImgsz, txtMinFrames, txtMinConf, txtStrong, txtGap, txtMaxFrames;
        private Label lblEstimate, lblProgress, lblParams, lblPick;
        private ProgressBar prg;
        private TextBox txtLog;
        private int estimateSeq;
        private string outputDir;

        // ---- вкладка «Разметка» ----
        private Label lblAnnotInfo, lblAnnotStatus, lblKeys;
        private RadioButton rAll, rPilot, rExtra, rExtraYt, rVideo;
        private ComboBox cmbVideo;
        private CheckBox chkDraft;
        private Button btnDraft, btnAnnotate, btnStopA;
        private TextBox txtLogA;

        // ---- вкладка «Дообучение» ----
        private Label lblTrainInfo, lblTrainStatus;
        private TextBox txtName, txtEpochs, txtBatch, txtImgszTrain;
        private CheckBox chkResume;
        private ComboBox cmbRunModel, cmbEvalSplit;
        private Button btnCheck, btnPrepare, btnTrain, btnEval, btnPromote, btnOpenRuns, btnStopT;
        private TextBox txtLogT;

        // ---- общий фоновый процесс (одна задача одновременно) ----
        private Process jobProc;
        private string jobStopFlag;      // "" — при «Остановить» убивать процесс
        private string jobDesc;
        private TextBox jobLog;
        private Action<int> jobOnExit;
        private int jobTab;              // 1 = детекция, 2 = разметка, 3 = дообучение

        private Dictionary<string, object> info;
        private string lastAutoName = "";
        private string summaryBase = "";

        public MainForm(string root)
        {
            this.root = root;
            rawDir = Path.Combine(Path.Combine(root, "data"), "raw_videos");
            framesDir = Path.Combine(Path.Combine(root, "data"), "frames");
            pythonExe = Path.Combine(Path.Combine(Path.Combine(root, ".venv"), "Scripts"), "python.exe");
            stopFlag = Path.Combine(Path.GetTempPath(), "heli_wheels_stop.flag");

            Text = "Вертолётные колёса — центр управления (детекция / разметка / дообучение)";
            ClientSize = new Size(1020, 880);
            MinimumSize = new Size(900, 720);
            StartPosition = FormStartPosition.CenterScreen;
            Font = new Font("Segoe UI", 9.5f);
            AutoScaleMode = AutoScaleMode.Font;

            ToolTip tip = new ToolTip();
            tip.AutoPopDelay = 20000;
            tip.InitialDelay = 350;
            tip.ReshowDelay = 200;
            tip.ShowAlways = true;

            // ---- заголовок со сводкой ----
            lblSummary = new Label();
            lblSummary.Text = "Сводка загружается…";
            lblSummary.Location = new Point(14, 10);
            lblSummary.Size = new Size(840, 36);
            lblSummary.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(lblSummary);

            btnRefresh = new Button();
            btnRefresh.Text = "Обновить";
            btnRefresh.Location = new Point(878, 10);
            btnRefresh.Size = new Size(120, 30);
            btnRefresh.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnRefresh.Click += delegate { RefreshInfo(); };
            Controls.Add(btnRefresh);

            tabs = new TabControl();
            tabs.Location = new Point(10, 52);
            tabs.Size = new Size(998, 816);
            tabs.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(tabs);

            TabPage tpDetect = new TabPage("Детекция");
            TabPage tpAnnot = new TabPage("Разметка");
            TabPage tpTrain = new TabPage("Дообучение");
            tabs.TabPages.Add(tpDetect);
            tabs.TabPages.Add(tpAnnot);
            tabs.TabPages.Add(tpTrain);

            BuildDetectTab(tpDetect, tip);
            BuildAnnotTab(tpAnnot, tip);
            BuildTrainTab(tpTrain, tip);

            Load += delegate
            {
                LoadVideos(null);
                RefreshInfo();
            };
            FormClosing += delegate(object s, FormClosingEventArgs e)
            {
                if (jobProc != null && !jobProc.HasExited)
                {
                    if (MessageBox.Show("Идёт задача («" + jobDesc + "»). Прервать её?", "Центр управления",
                            MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
                    {
                        e.Cancel = true;
                        return;
                    }
                    if (!string.IsNullOrEmpty(jobStopFlag))
                    {
                        try { File.WriteAllText(jobStopFlag, "stop"); } catch { }
                        try { jobProc.WaitForExit(15000); } catch { }
                    }
                    else
                    {
                        try { jobProc.Kill(); } catch { }
                    }
                }
            };
        }

        // ==================================================================
        // Вкладка «Детекция»
        // ==================================================================
        private void BuildDetectTab(TabPage tp, ToolTip tip)
        {
            Label lblModel = new Label();
            lblModel.Text = "Модель для прогона (runs\\train):";
            lblModel.Location = new Point(14, 12);
            lblModel.AutoSize = true;
            lblModel.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
            lblModel.ForeColor = Color.FromArgb(0, 70, 160);
            tp.Controls.Add(lblModel);

            cmbModel = new ComboBox();
            cmbModel.DropDownStyle = ComboBoxStyle.DropDownList;
            cmbModel.Location = new Point(14, 38);
            cmbModel.Size = new Size(360, 26);
            cmbModel.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            cmbModel.ForeColor = Color.FromArgb(0, 70, 160);
            tip.SetToolTip(cmbModel, "Какая модель используется в прогоне. yolo11n_640 — быстрая основная; "
                + "yolo11n_960_b4 и др. — другие обученные запуски из runs\\train. "
                + "Выбранная модель показывается в строке «Модель» и в статусе запуска. "
                + "Список обновляется кнопкой «Обновить» сверху окна.");
            cmbModel.SelectedIndexChanged += delegate { RefreshSummaryModel(); if (jobProc == null) UpdateEstimate(); };
            tp.Controls.Add(cmbModel);

            lblPick = new Label();
            lblPick.Text = "Видео из data\\raw_videos (добавьте своё кнопкой «Добавить видео…»):";
            lblPick.Location = new Point(390, 14);
            lblPick.AutoSize = true;
            tp.Controls.Add(lblPick);

            cmbVideos = new ComboBox();
            cmbVideos.DropDownStyle = ComboBoxStyle.DropDownList;
            cmbVideos.Location = new Point(14, 70);
            cmbVideos.Size = new Size(690, 26);
            cmbVideos.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            cmbVideos.SelectedIndexChanged += delegate { UpdateEstimate(); };
            tp.Controls.Add(cmbVideos);

            btnRefreshVideos = new Button();
            btnRefreshVideos.Text = "Обновить";
            btnRefreshVideos.Location = new Point(714, 68);
            btnRefreshVideos.Size = new Size(104, 28);
            btnRefreshVideos.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnRefreshVideos.Click += delegate { LoadVideos(null); };
            tp.Controls.Add(btnRefreshVideos);

            btnAdd = new Button();
            btnAdd.Text = "Добавить видео…";
            btnAdd.Location = new Point(824, 68);
            btnAdd.Size = new Size(150, 28);
            btnAdd.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnAdd.Click += delegate { AddVideo(); };
            tp.Controls.Add(btnAdd);

            lblParams = new Label();
            lblParams.Text = "";
            lblParams.Location = new Point(14, 106);
            lblParams.Size = new Size(950, 20);
            lblParams.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            lblParams.ForeColor = Color.DimGray;
            tp.Controls.Add(lblParams);

            lblEstimate = new Label();
            lblEstimate.Text = "Примерное время выполнения: —";
            lblEstimate.Location = new Point(14, 128);
            lblEstimate.Size = new Size(950, 20);
            lblEstimate.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            lblEstimate.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            tp.Controls.Add(lblEstimate);

            grpParams = new GroupBox();
            grpParams.Text = "Параметры обработки на этот прогон (по умолчанию — рекомендуемые; меняйте при необходимости)";
            grpParams.Location = new Point(14, 154);
            grpParams.Size = new Size(960, 160);
            grpParams.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(grpParams);

            int x1 = 12, x2 = 244, x3 = 476, x4 = 708;
            txtConf = AddParamField(grpParams, tip, "conf (порог детекций)", DefConf, x1, 22,
                "Порог уверенности детекций, 0..1. По умолчанию 0.05. Больше — меньше ложных, но можно потерять мелкие/слабые колёса.");
            txtIou = AddParamField(grpParams, tip, "iou (порог NMS)", DefIou, x2, 22,
                "Порог IoU для подавления перекрывающихся боксов (NMS), 0..1. По умолчанию 0.5.");
            txtImgsz = AddParamField(grpParams, tip, "imgsz (размер входа)", DefImgsz, x3, 22,
                "Размер входа сети: целое 320..1280, кратно 32. По умолчанию 640. 960 — лучше на мелких колёсах, но ~2.25 раза медленнее.");
            txtMinFrames = AddParamField(grpParams, tip, "min-track-frames (кадров)", DefMinTrackFrames, x4, 22,
                "Сколько кадров трек должен продержаться, чтобы считаться колесом. По умолчанию 12. 0 — фильтр по длине выключен.");

            txtMinConf = AddParamField(grpParams, tip, "min-track-conf (медиана)", DefMinTrackConf, x1, 74,
                "Минимальная медианная уверенность трека, 0..1. По умолчанию 0.50.");
            txtStrong = AddParamField(grpParams, tip, "strong-conf (сильный пик)", DefStrongConf, x2, 74,
                "Если у трека был кадр с conf >= этого порога, трек остаётся даже при низкой медиане. По умолчанию 0.75.");
            txtGap = AddParamField(grpParams, tip, "max-gap (кадров)", DefMaxGap, x3, 74,
                "Максимальный пропуск (кадров) внутри трека, который заполняется линейной интерполяцией. По умолчанию 15. 0 — интерполяция выключена.");
            txtMaxFrames = AddParamField(grpParams, tip, "max-frames (0 = все)", DefMaxFrames, x4, 74,
                "Обработать только первые N кадров видео (для быстрой проверки параметров). 0 — все кадры.");

            chkTta = new CheckBox();
            chkTta.Text = "TTA: точнее на мелких колёсах, но примерно вдвое медленнее";
            chkTta.Checked = true;
            chkTta.Location = new Point(12, 124);
            chkTta.Size = new Size(430, 26);
            tip.SetToolTip(chkTta, "Test-time augmentation: инференс с несколькими преобразованиями кадра. Включено по умолчанию для файлов.");
            grpParams.Controls.Add(chkTta);

            chkNoVideo = new CheckBox();
            chkNoVideo.Text = "не сохранять размеченное видео (быстрее, только CSV/meta)";
            chkNoVideo.Checked = false;
            chkNoVideo.Location = new Point(450, 124);
            chkNoVideo.Size = new Size(360, 26);
            tip.SetToolTip(chkNoVideo, "Не писать <имя>_annotated.mp4: экономит ~10–15% времени и место на диске.");
            grpParams.Controls.Add(chkNoVideo);

            Button btnReset = new Button();
            btnReset.Text = "Сбросить к умолчаниям";
            btnReset.Location = new Point(812, 122);
            btnReset.Size = new Size(136, 28);
            btnReset.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            tip.SetToolTip(btnReset, "Вернуть все поля и флажки к значениям по умолчанию (как в detect_wheels.py).");
            btnReset.Click += delegate { ResetParams(); };
            grpParams.Controls.Add(btnReset);

            btnStart = new Button();
            btnStart.Text = "▶  Запустить обработку";
            btnStart.Location = new Point(14, 330);
            btnStart.Size = new Size(220, 36);
            btnStart.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            btnStart.Click += delegate { StartDetect(); };
            tp.Controls.Add(btnStart);

            btnStop = new Button();
            btnStop.Text = "■  Остановить (сохранить частично)";
            btnStop.Location = new Point(244, 330);
            btnStop.Size = new Size(260, 36);
            btnStop.Enabled = false;
            btnStop.Click += delegate { StopJob(); };
            tp.Controls.Add(btnStop);

            btnOpen = new Button();
            btnOpen.Text = "Открыть папку результатов";
            btnOpen.Location = new Point(700, 330);
            btnOpen.Size = new Size(274, 36);
            btnOpen.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnOpen.Enabled = false;
            btnOpen.Click += delegate { OpenResults(); };
            tp.Controls.Add(btnOpen);

            prg = new ProgressBar();
            prg.Location = new Point(14, 376);
            prg.Size = new Size(960, 20);
            prg.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            prg.Minimum = 0;
            prg.Maximum = 100;
            tp.Controls.Add(prg);

            lblProgress = new Label();
            lblProgress.Text = "Готово к запуску. Выберите видео и нажмите «Запустить обработку».";
            lblProgress.Location = new Point(14, 402);
            lblProgress.Size = new Size(960, 20);
            lblProgress.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(lblProgress);

            txtLog = new TextBox();
            txtLog.Multiline = true;
            txtLog.ReadOnly = true;
            txtLog.ScrollBars = ScrollBars.Both;
            txtLog.WordWrap = false;
            txtLog.Font = new Font("Consolas", 9.5f);
            txtLog.Location = new Point(14, 430);
            txtLog.Size = new Size(960, 338);
            txtLog.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(txtLog);

            // смена TTA / «без видео» / imgsz / лимита кадров сразу пересчитывает оценку времени
            EventHandler onEst = delegate { if (jobProc == null) UpdateEstimate(); };
            chkTta.CheckedChanged += onEst;
            chkNoVideo.CheckedChanged += onEst;
            txtImgsz.Leave += onEst;
            txtMaxFrames.Leave += onEst;
            txtImgsz.KeyDown += delegate(object s, KeyEventArgs e)
            {
                if (e.KeyCode == Keys.Enter) { UpdateEstimate(); e.SuppressKeyPress = true; }
            };
            txtMaxFrames.KeyDown += delegate(object s, KeyEventArgs e)
            {
                if (e.KeyCode == Keys.Enter) { UpdateEstimate(); e.SuppressKeyPress = true; }
            };
        }

        private TextBox AddParamField(GroupBox grp, ToolTip tip, string caption, object value, int x, int y, string hint)
        {
            Label lbl = new Label();
            lbl.Text = caption;
            lbl.AutoSize = true;
            lbl.Location = new Point(x, y);
            tip.SetToolTip(lbl, hint);
            grp.Controls.Add(lbl);

            TextBox tb = new TextBox();
            tb.Text = Convert.ToString(value, CultureInfo.InvariantCulture);
            tb.Location = new Point(x, y + 19);
            tb.Size = new Size(150, 24);
            tip.SetToolTip(tb, hint);
            grp.Controls.Add(tb);
            return tb;
        }

        // ==================================================================
        // Вкладка «Разметка»
        // ==================================================================
        private void BuildAnnotTab(TabPage tp, ToolTip tip)
        {
            lblAnnotInfo = new Label();
            lblAnnotInfo.Text = "Сводка загружается…";
            lblAnnotInfo.Location = new Point(14, 14);
            lblAnnotInfo.Size = new Size(960, 86);
            lblAnnotInfo.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(lblAnnotInfo);

            GroupBox grpScope = new GroupBox();
            grpScope.Text = "Что открывать (сколько размечено видно выше)";
            grpScope.Location = new Point(14, 106);
            grpScope.Size = new Size(960, 130);
            grpScope.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(grpScope);

            rAll = new RadioButton();
            rAll.Text = "Все неразмеченные кадры (--all)";
            rAll.Location = new Point(12, 22);
            rAll.Size = new Size(430, 22);
            rAll.Checked = true;
            grpScope.Controls.Add(rAll);

            rPilot = new RadioButton();
            rPilot.Text = "Пилот";
            rPilot.Location = new Point(12, 48);
            rPilot.Size = new Size(430, 22);
            grpScope.Controls.Add(rPilot);

            rExtra = new RadioButton();
            rExtra.Text = "Батч 2";
            rExtra.Location = new Point(12, 74);
            rExtra.Size = new Size(430, 22);
            grpScope.Controls.Add(rExtra);

            rExtraYt = new RadioButton();
            rExtraYt.Text = "Батч 3";
            rExtraYt.Location = new Point(12, 100);
            rExtraYt.Size = new Size(430, 22);
            grpScope.Controls.Add(rExtraYt);

            rVideo = new RadioButton();
            rVideo.Text = "Один ролик (--video):";
            rVideo.Location = new Point(460, 22);
            rVideo.Size = new Size(220, 22);
            grpScope.Controls.Add(rVideo);

            cmbVideo = new ComboBox();
            cmbVideo.DropDownStyle = ComboBoxStyle.DropDownList;
            cmbVideo.Location = new Point(460, 48);
            cmbVideo.Size = new Size(300, 26);
            cmbVideo.Enabled = false;
            grpScope.Controls.Add(cmbVideo);

            chkDraft = new CheckBox();
            chkDraft.Text = "сначала сделать черновики моделью (predraft) — на кадрах будут стоять боксы модели";
            chkDraft.Checked = true;
            chkDraft.Location = new Point(460, 80);
            chkDraft.Size = new Size(480, 40);
            tip.SetToolTip(chkDraft, "predraft_labels.py прогоняет модель и кладёт предлагаемые боксы в data/draft_labels. В аннотаторе: D — принять, X затем D — отклонить (кадр без колёс).");
            grpScope.Controls.Add(chkDraft);

            EventHandler scopeChanged = delegate
            {
                cmbVideo.Enabled = rVideo.Checked;
                chkDraft.Enabled = !rVideo.Checked;
            };
            rAll.CheckedChanged += scopeChanged;
            rPilot.CheckedChanged += scopeChanged;
            rExtra.CheckedChanged += scopeChanged;
            rExtraYt.CheckedChanged += scopeChanged;
            rVideo.CheckedChanged += scopeChanged;

            btnDraft = new Button();
            btnDraft.Text = "1) Создать черновики (модель)";
            btnDraft.Location = new Point(14, 246);
            btnDraft.Size = new Size(240, 36);
            tip.SetToolTip(btnDraft, "Запускает predraft_labels.py для выбранного охвата. Нужна GPU (несколько минут на сотни кадров).");
            btnDraft.Click += delegate { StartDraft(); };
            tp.Controls.Add(btnDraft);

            btnAnnotate = new Button();
            btnAnnotate.Text = "2) Открыть аннотатор";
            btnAnnotate.Location = new Point(264, 246);
            btnAnnotate.Size = new Size(240, 36);
            btnAnnotate.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            tip.SetToolTip(btnAnnotate, "Открывает annotate.py (окно OpenCV). После выхода (Q) сводка обновится автоматически.");
            btnAnnotate.Click += delegate { StartAnnotate(); };
            tp.Controls.Add(btnAnnotate);

            btnStopA = new Button();
            btnStopA.Text = "■ Остановить";
            btnStopA.Location = new Point(514, 246);
            btnStopA.Size = new Size(140, 36);
            btnStopA.Enabled = false;
            btnStopA.Click += delegate { StopJob(); };
            tp.Controls.Add(btnStopA);

            lblKeys = new Label();
            lblKeys.Text = "В аннотаторе: ЛКМ-протяжка — bbox вокруг колеса; D/→ — следующий кадр; A/← — предыдущий; V/Tab — следующий ролик; B — предыдущий;\r\nПробел — следующий неразмеченный; Delete — удалить выбранный; X — очистить кадр; Q — выход (сохраняется по ходу).\r\nЗум: колесо мыши; панорама — правая кнопка; 0 — вписать. Кадр без боксов не сохраняется (игнорируется). Черновик: D — принять, X затем D — отклонить.";
            lblKeys.Location = new Point(14, 292);
            lblKeys.Size = new Size(960, 58);
            lblKeys.ForeColor = Color.DimGray;
            tp.Controls.Add(lblKeys);

            lblAnnotStatus = new Label();
            lblAnnotStatus.Text = "Выберите охват и нажмите «Открыть аннотатор».";
            lblAnnotStatus.Location = new Point(14, 352);
            lblAnnotStatus.Size = new Size(960, 20);
            lblAnnotStatus.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(lblAnnotStatus);

            txtLogA = new TextBox();
            txtLogA.Multiline = true;
            txtLogA.ReadOnly = true;
            txtLogA.ScrollBars = ScrollBars.Both;
            txtLogA.WordWrap = false;
            txtLogA.Font = new Font("Consolas", 9.5f);
            txtLogA.Location = new Point(14, 378);
            txtLogA.Size = new Size(960, 392);
            txtLogA.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(txtLogA);
        }

        // ==================================================================
        // Вкладка «Дообучение»
        // ==================================================================
        private void BuildTrainTab(TabPage tp, ToolTip tip)
        {
            lblTrainInfo = new Label();
            lblTrainInfo.Text = "Сводка загружается…";
            lblTrainInfo.Location = new Point(14, 14);
            lblTrainInfo.Size = new Size(960, 112);
            lblTrainInfo.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(lblTrainInfo);

            GroupBox grpTrain = new GroupBox();
            grpTrain.Text = "Обучение (занимает часы: ~88 с/эпоха на GTX 970, до 100 эпох с ранней остановкой)";
            grpTrain.Location = new Point(14, 132);
            grpTrain.Size = new Size(960, 86);
            grpTrain.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(grpTrain);

            txtName = AddParamField(grpTrain, tip, "name (имя запуска)", "yolo11n_640_b4", 12, 22,
                "Папка в runs/train. Новая модель обучается в отдельную папку, чтобы не затирать текущую; «сделать основной» — отдельной кнопкой.");
            txtEpochs = AddParamField(grpTrain, tip, "epochs", 100, 250, 22,
                "Число эпох. По умолчанию 100, ранняя остановка при отсутствии роста mAP 25 эпох (patience).");
            txtBatch = AddParamField(grpTrain, tip, "batch", 8, 490, 22,
                "Размер батча. 8 — для GTX 970 (4 ГБ). Меньше, если не хватает памяти.");
            txtImgszTrain = AddParamField(grpTrain, tip, "imgsz", DefImgsz, 730, 22,
                "Размер входа при обучении. 640 по умолчанию; 960 — лучше на мелких колёсах, но дольше и тяжелее по памяти.");

            chkResume = new CheckBox();
            chkResume.Text = "продолжить прерванное обучение (--resume, нужен weights\\last.pt в выбранной папке)";
            chkResume.Location = new Point(12, 60);
            chkResume.Size = new Size(560, 22);
            tip.SetToolTip(chkResume, "train.py --resume продолжает обучение с последнего чекпоинта выбранного name.");
            grpTrain.Controls.Add(chkResume);

            btnTrain = new Button();
            btnTrain.Text = "Обучить";
            btnTrain.Location = new Point(730, 54);
            btnTrain.Size = new Size(216, 28);
            btnTrain.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            btnTrain.Click += delegate { StartTrain(); };
            grpTrain.Controls.Add(btnTrain);

            GroupBox grpModel = new GroupBox();
            grpModel.Text = "Оценка и смена основной модели";
            grpModel.Location = new Point(14, 226);
            grpModel.Size = new Size(960, 60);
            grpModel.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(grpModel);

            Label lblModel = new Label();
            lblModel.Text = "Модель (папка в runs\\train):";
            lblModel.Location = new Point(12, 26);
            lblModel.AutoSize = true;
            grpModel.Controls.Add(lblModel);

            cmbRunModel = new ComboBox();
            cmbRunModel.DropDownStyle = ComboBoxStyle.DropDownList;
            cmbRunModel.Location = new Point(200, 22);
            cmbRunModel.Size = new Size(300, 26);
            grpModel.Controls.Add(cmbRunModel);

            Label lblSplit = new Label();
            lblSplit.Text = "Сплит:";
            lblSplit.Location = new Point(512, 26);
            lblSplit.AutoSize = true;
            grpModel.Controls.Add(lblSplit);

            cmbEvalSplit = new ComboBox();
            cmbEvalSplit.DropDownStyle = ComboBoxStyle.DropDownList;
            cmbEvalSplit.Items.AddRange(new object[] { "val", "test" });
            cmbEvalSplit.SelectedIndex = 1;
            cmbEvalSplit.Location = new Point(556, 22);
            cmbEvalSplit.Size = new Size(80, 26);
            grpModel.Controls.Add(cmbEvalSplit);

            btnEval = new Button();
            btnEval.Text = "Оценить";
            btnEval.Location = new Point(648, 20);
            btnEval.Size = new Size(140, 28);
            btnEval.Click += delegate { StartEval(); };
            grpModel.Controls.Add(btnEval);

            btnPromote = new Button();
            btnPromote.Text = "Сделать основной";
            btnPromote.Location = new Point(796, 20);
            btnPromote.Size = new Size(150, 28);
            tip.SetToolTip(btnPromote, "Переименовывает выбранную папку в yolo11n_640 (текущая основная сохраняется как yolo11n_640_prev_<дата>) и копирует best.pt в dist\\model\\best.pt. Все скрипты и лаунчер подхватят её автоматически.");
            btnPromote.Click += delegate { PromoteModel(); };
            grpModel.Controls.Add(btnPromote);

            btnCheck = new Button();
            btnCheck.Text = "Проверить разметку";
            btnCheck.Location = new Point(14, 296);
            btnCheck.Size = new Size(220, 32);
            btnCheck.Click += delegate { StartJob("scripts\\dataset_stats.py --check-frames", "", "проверка разметки", txtLogT, 3, delegate(int code) { lblTrainStatus.Text = code == 0 ? "Проверка завершена (смотрите лог)." : "Проверка завершилась с ошибкой."; RefreshInfo(); }); };
            tp.Controls.Add(btnCheck);

            btnPrepare = new Button();
            btnPrepare.Text = "Собрать датасет";
            btnPrepare.Location = new Point(244, 296);
            btnPrepare.Size = new Size(220, 32);
            tip.SetToolTip(btnPrepare, "prepare_dataset.py пересобирает data/dataset по сплиту из data/videos.csv. Запускать после доразметки и перед обучением.");
            btnPrepare.Click += delegate { StartJob("scripts\\prepare_dataset.py", "", "сборка датасета", txtLogT, 3, delegate(int code) { lblTrainStatus.Text = code == 0 ? "Датасет собран. Можно обучать." : "Сборка завершилась с ошибкой."; RefreshInfo(); }); };
            tp.Controls.Add(btnPrepare);

            btnOpenRuns = new Button();
            btnOpenRuns.Text = "Открыть папку runs\\train";
            btnOpenRuns.Location = new Point(474, 296);
            btnOpenRuns.Size = new Size(220, 32);
            btnOpenRuns.Click += delegate
            {
                string d = Path.Combine(Path.Combine(root, "runs"), "train");
                if (!Directory.Exists(d)) Directory.CreateDirectory(d);
                try { Process.Start("explorer.exe", "\"" + d + "\""); } catch { }
            };
            tp.Controls.Add(btnOpenRuns);

            btnStopT = new Button();
            btnStopT.Text = "■ Остановить задачу";
            btnStopT.Location = new Point(704, 296);
            btnStopT.Size = new Size(270, 32);
            btnStopT.Enabled = false;
            tip.SetToolTip(btnStopT, "Прерывает текущую задачу (обучение сохраняет weights\\last.pt — потом можно «продолжить»).");
            btnStopT.Click += delegate { StopJob(); };
            tp.Controls.Add(btnStopT);

            lblTrainStatus = new Label();
            lblTrainStatus.Text = "Порядок: разметить → проверить → собрать датасет → обучить → оценить → сделать основной.";
            lblTrainStatus.Location = new Point(14, 336);
            lblTrainStatus.Size = new Size(960, 20);
            lblTrainStatus.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(lblTrainStatus);

            txtLogT = new TextBox();
            txtLogT.Multiline = true;
            txtLogT.ReadOnly = true;
            txtLogT.ScrollBars = ScrollBars.Both;
            txtLogT.WordWrap = false;
            txtLogT.Font = new Font("Consolas", 9.5f);
            txtLogT.Location = new Point(14, 362);
            txtLogT.Size = new Size(960, 408);
            txtLogT.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            tp.Controls.Add(txtLogT);
        }

        // ==================================================================
        // Сводка проекта (scripts/project_info.py -> JSON)
        // ==================================================================
        private static string RunProjectInfoSync(string rootDir)
        {
            try
            {
                string py = Path.Combine(Path.Combine(Path.Combine(rootDir, ".venv"), "Scripts"), "python.exe");
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = py;
                psi.Arguments = "scripts\\project_info.py";
                psi.WorkingDirectory = rootDir;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.StandardOutputEncoding = Encoding.UTF8;
                psi.StandardErrorEncoding = Encoding.UTF8;
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                psi.EnvironmentVariables["PYTHONUTF8"] = "1";
                using (Process p = Process.Start(psi))
                {
                    string text = p.StandardOutput.ReadToEnd();
                    p.StandardError.ReadToEnd();
                    if (!p.WaitForExit(60000)) { try { p.Kill(); } catch { } }
                    return text;
                }
            }
            catch
            {
                return null;
            }
        }

        private static Dictionary<string, object> TryParseInfo(string json)
        {
            if (string.IsNullOrEmpty(json)) return null;
            try
            {
                return (Dictionary<string, object>)new JavaScriptSerializer().DeserializeObject(json.Trim());
            }
            catch
            {
                return null;
            }
        }

        private static object Get(Dictionary<string, object> d, string key)
        {
            if (d == null) return null;
            object v;
            return d.TryGetValue(key, out v) ? v : null;
        }

        private static Dictionary<string, object> AsDict(object v)
        {
            return v as Dictionary<string, object>;
        }

        private static int ToInt(object v)
        {
            try { return v == null ? 0 : Convert.ToInt32(v); }
            catch { return 0; }
        }

        private static double ToDbl(object v)
        {
            try { return v == null ? 0 : Convert.ToDouble(v, CultureInfo.InvariantCulture); }
            catch { return 0; }
        }

        private void RefreshInfo()
        {
            ThreadPool.QueueUserWorkItem(delegate
            {
                string json = RunProjectInfoSync(root);
                try
                {
                    if (!IsDisposed) BeginInvoke(new Action(delegate { ApplyInfo(TryParseInfo(json)); }));
                }
                catch { }
            });
        }

        private void ApplyInfo(Dictionary<string, object> inf)
        {
            info = inf;
            if (info == null)
            {
                lblSummary.Text = "Не удалось получить сводку (проверьте .venv и scripts\\project_info.py).";
                return;
            }
            Dictionary<string, object> ds = AsDict(Get(info, "dataset"));
            Dictionary<string, object> model = AsDict(Get(info, "model"));
            Dictionary<string, object> best = AsDict(Get(model, "best"));

            int bbox = ToInt(Get(info, "bboxes"));
            int labeled = ToInt(Get(info, "labeled_frames"));
            int vidsL = ToInt(Get(info, "videos_with_labels"));
            int vids = ToInt(Get(info, "videos_total"));
            int unlabeled = ToInt(Get(info, "unlabeled_frames"));

            StringBuilder sb = new StringBuilder();
            sb.Append("Разметка: ").Append(labeled).Append(" кадров / ").Append(bbox)
              .Append(" bbox в ").Append(vidsL).Append(" из ").Append(vids)
              .Append(" роликов (неразмеченных кадров: ").Append(unlabeled).Append(")");
            if (ds != null)
            {
                AppendSplit(sb, ds, "train");
                AppendSplit(sb, ds, "val");
                AppendSplit(sb, ds, "test");
            }
            if (model != null && ToInt(Get(model, "exists")) == 1)
            {
                sb.Append("  |  Модель: yolo11n_640");
                if (best != null)
                {
                    sb.Append(" (эпоха ").Append(ToInt(Get(best, "epoch")))
                      .Append(", mAP50 ").Append(ToDbl(Get(best, "mAP50")).ToString("0.000", CultureInfo.InvariantCulture))
                      .Append(", mAP50-95 ").Append(ToDbl(Get(best, "mAP50_95")).ToString("0.000", CultureInfo.InvariantCulture))
                      .Append(")");
                }
            }
            else
            {
                sb.Append("  |  Модель: нет runs\\train\\yolo11n_640");
            }
            double free = ToDbl(Get(info, "disk_free_gb"));
            if (free > 0) sb.Append("  |  Свободно на диске: ").Append(free.ToString("0.0", CultureInfo.InvariantCulture)).Append(" ГБ");
            summaryBase = sb.ToString();
            lblSummary.Text = summaryBase;

            // ---- вкладка «Разметка» ----
            StringBuilder ab = new StringBuilder();
            ArrayList batches = Get(info, "batches") as ArrayList;
            if (batches != null)
            {
                foreach (object o in batches)
                {
                    Dictionary<string, object> b = AsDict(o);
                    if (b == null) continue;
                    ab.Append("• ").Append(Get(b, "title")).Append(": размечено ")
                      .Append(ToInt(Get(b, "done"))).Append(" из ").Append(ToInt(Get(b, "total")))
                      .Append(" кадров (").Append(ToInt(Get(b, "done_bboxes"))).Append(" bbox)\r\n");
                }
            }
            Dictionary<string, object> drafts = AsDict(Get(info, "drafts"));
            ab.Append("Черновики модели (data\\draft_labels): ").Append(ToInt(Get(drafts, "frames")))
              .Append(" кадров / ").Append(ToInt(Get(drafts, "bboxes"))).Append(" bbox");
            lblAnnotInfo.Text = ab.ToString();

            rPilot.Text = "Пилот (data\\pilot_frames.txt) — " + BatchText(batches, "pilot");
            rExtra.Text = "Батч 2 (data\\extra_frames.txt) — " + BatchText(batches, "extra");
            rExtraYt.Text = "Батч 3 (data\\extra_frames_yt.txt) — " + BatchText(batches, "extra_yt");

            // ---- вкладка «Дообучение» ----
            StringBuilder tb = new StringBuilder();
            if (ds != null)
            {
                tb.Append("Датасет (data\\dataset): ");
                if (ToInt(Get(ds, "built")) == 1)
                    tb.Append("собран — ").Append(FullSplit(ds, "train")).Append(" | ")
                      .Append(FullSplit(ds, "val")).Append(" | ").Append(FullSplit(ds, "test"));
                else
                    tb.Append("НЕ собран — нажмите «Собрать датасет»");
                tb.Append("\r\n");
            }
            tb.Append("Запуски в runs\\train:\r\n");
            ArrayList runs = Get(info, "runs") as ArrayList;
            if (runs != null)
            {
                List<string> names = new List<string>();
                foreach (object o in runs)
                {
                    Dictionary<string, object> r = AsDict(o);
                    if (r == null) continue;
                    string nm = Convert.ToString(Get(r, "name"));
                    names.Add(nm);
                    Dictionary<string, object> rb = AsDict(Get(r, "best"));
                    string mark = nm == "yolo11n_640" ? " [основная]" : "";
                    if (rb != null)
                        tb.Append("• ").Append(nm).Append(mark).Append(" — эпоха ").Append(ToInt(Get(rb, "epoch")))
                          .Append(", mAP50 ").Append(ToDbl(Get(rb, "mAP50")).ToString("0.000", CultureInfo.InvariantCulture))
                          .Append(", mAP50-95 ").Append(ToDbl(Get(rb, "mAP50_95")).ToString("0.000", CultureInfo.InvariantCulture))
                          .Append("\r\n");
                    else
                        tb.Append("• ").Append(nm).Append(mark).Append(" — (results.csv нет)\r\n");
                }
                FillCombo(cmbRunModel, names, "yolo11n_640");
                FillCombo(cmbModel, names, "yolo11n_640");
            }
            RefreshSummaryModel();
            lblTrainInfo.Text = tb.ToString();

            // имя нового запуска по умолчанию: yolo11n_640_b{n+1}
            int maxB = 0;
            string trainRoot = Path.Combine(Path.Combine(root, "runs"), "train");
            if (Directory.Exists(trainRoot))
            {
                foreach (string d in Directory.GetDirectories(trainRoot))
                {
                    string n = Path.GetFileName(d);
                    Match m = Regex.Match(n, @"^yolo11n_640_b(\d+)$");
                    if (m.Success)
                    {
                        int k = 0;
                        int.TryParse(m.Groups[1].Value, out k);
                        if (k > maxB) maxB = k;
                    }
                }
            }
            string auto = "yolo11n_640_b" + (maxB + 1);
            if (lastAutoName == "" || txtName.Text == "" || txtName.Text == lastAutoName)
            {
                txtName.Text = auto;
                lastAutoName = auto;
            }

            // список роликов для «Один ролик»
            List<string> vids2 = new List<string>();
            if (Directory.Exists(framesDir))
                foreach (string d in Directory.GetDirectories(framesDir))
                    vids2.Add(Path.GetFileName(d));
            FillCombo(cmbVideo, vids2, "");
        }

        /// <summary>В верхней сводке дописывает, какая модель выбрана для прогона, если это не основная yolo11n_640.</summary>
        private void RefreshSummaryModel()
        {
            if (summaryBase == "") return;
            string sel = cmbModel.SelectedItem == null ? "" : cmbModel.SelectedItem.ToString();
            string extra = (sel != "" && sel != "yolo11n_640") ? ("  |  В прогоне выбрана модель: " + sel) : "";
            lblSummary.Text = summaryBase + extra;
        }

        private static void AppendSplit(StringBuilder sb, Dictionary<string, object> ds, string key)
        {
            Dictionary<string, object> s = AsDict(Get(ds, key));
            if (s == null) return;
            sb.Append("  |  ").Append(key).Append(": ").Append(ToInt(Get(s, "frames")))
              .Append(" кадр / ").Append(ToInt(Get(s, "bboxes"))).Append(" bbox");
        }

        private static string FullSplit(Dictionary<string, object> ds, string key)
        {
            Dictionary<string, object> s = AsDict(Get(ds, key));
            if (s == null) return key + " —";
            return key + " " + ToInt(Get(s, "frames")) + "/" + ToInt(Get(s, "bboxes"));
        }

        private static string BatchText(ArrayList batches, string key)
        {
            if (batches == null) return "?";
            foreach (object o in batches)
            {
                Dictionary<string, object> b = AsDict(o);
                if (b != null && string.Equals(Convert.ToString(Get(b, "key")), key, StringComparison.Ordinal))
                    return ToInt(Get(b, "done")) + "/" + ToInt(Get(b, "total")) + " кадров";
            }
            return "?";
        }

        private static void FillCombo(ComboBox cb, List<string> items, string select)
        {
            string cur = cb.Text;
            cb.Items.Clear();
            foreach (string s in items) cb.Items.Add(s);
            int idx = items.IndexOf(select);
            if (idx < 0 && items.IndexOf(cur) >= 0) idx = items.IndexOf(cur);
            cb.SelectedIndex = idx >= 0 ? idx : (items.Count > 0 ? 0 : -1);
        }

        // ==================================================================
        // Общий запуск фоновых процессов
        // ==================================================================
        private ProcessStartInfo MakePythonInfo(string arguments)
        {
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = pythonExe;
            psi.Arguments = arguments;
            psi.WorkingDirectory = root;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
            return psi;
        }

        /// <summary>Запускает скрипт в фоне. stopFlagOrNull — путь файла-флага ('' = убивать по «Остановить»).</summary>
        private void StartJob(string args, string stopFlagOrNull, string desc, TextBox log, int tab, Action<int> onExit)
        {
            if (jobProc != null && !jobProc.HasExited)
            {
                MessageBox.Show("Уже идёт задача («" + jobDesc + "»). Дождитесь завершения или нажмите её «Остановить».",
                    "Центр управления", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            if (!File.Exists(pythonExe))
            {
                MessageBox.Show("Не найден " + pythonExe + "\nПроверьте окружение (.venv) — раздел 11 инструкции.",
                    "Центр управления", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            jobDesc = desc;
            jobLog = log;
            jobStopFlag = stopFlagOrNull;
            jobOnExit = onExit;
            jobTab = tab;
            log.Clear();
            AppendLog(log, "Запуск: " + args);
            AppendLog(log, "");
            try
            {
                Process p = new Process();
                p.StartInfo = MakePythonInfo(args);
                p.EnableRaisingEvents = true;
                p.OutputDataReceived += delegate(object s, DataReceivedEventArgs e) { OnJobLine(e.Data); };
                p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
                {
                    if (e.Data != null) OnJobLine("[stderr] " + e.Data);
                };
                p.Exited += delegate { OnJobExited(); };
                jobProc = p;
                SetBusy(true);
                p.Start();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
            }
            catch (Exception ex)
            {
                jobProc = null;
                SetBusy(false);
                AppendLog(log, "Не удалось запустить: " + ex.Message);
                MessageBox.Show("Не удалось запустить: " + ex.Message, "Центр управления",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void StopJob()
        {
            if (jobProc == null || jobProc.HasExited) return;
            if (!string.IsNullOrEmpty(jobStopFlag))
            {
                try { File.WriteAllText(jobStopFlag, "stop"); } catch { }
                SetBusy(false); // кнопки разблокируем, процесс сам завершится
                if (jobLog != null) AppendLog(jobLog, "[!] Отправлен сигнал остановки (частичные результаты сохранятся).");
            }
            else
            {
                try { jobProc.Kill(); } catch { }
                if (jobLog != null) AppendLog(jobLog, "[!] Задача прервана.");
            }
        }

        private void OnJobLine(string line)
        {
            if (line == null) return;
            try
            {
                if (!IsDisposed) BeginInvoke(new Action(delegate
                {
                    if (jobLog != null) AppendLog(jobLog, line);
                    if (jobTab == 1)
                    {
                        Match m = ProgressRe.Match(line);
                        if (m.Success)
                        {
                            int v = 0;
                            int.TryParse(m.Groups[1].Value, out v);
                            if (v < 0) v = 0;
                            if (v > 100) v = 100;
                            if (v >= prg.Value) prg.Value = v;
                            lblProgress.Text = line.Trim();
                        }
                        else
                        {
                            string t = line.Trim();
                            if (t.StartsWith("Этап ") || t.StartsWith("Старт") || t.StartsWith("[!]"))
                                lblProgress.Text = t;
                        }
                    }
                }));
            }
            catch { }
        }

        private void OnJobExited()
        {
            try
            {
                if (!IsDisposed) BeginInvoke(new Action(delegate
                {
                    int code = -1;
                    try
                    {
                        if (jobProc != null)
                        {
                            jobProc.WaitForExit();
                            code = jobProc.ExitCode;
                        }
                    }
                    catch { }
                    jobProc = null;
                    SetBusy(false);
                    if (jobLog != null) AppendLog(jobLog, "--- завершено, код " + code + " ---");
                    if (jobTab == 1)
                    {
                        if (code == 0)
                        {
                            prg.Value = 100;
                            string stem = cmbVideos.SelectedItem == null ? "" : Path.GetFileNameWithoutExtension(cmbVideos.SelectedItem.ToString());
                            lblProgress.Text = "Готово. Результаты в outputs\\" + stem + " (видео, CSV, meta).";
                            btnOpen.Enabled = outputDir != null && Directory.Exists(outputDir);
                        }
                        else if (code == 130)
                        {
                            string stem = cmbVideos.SelectedItem == null ? "" : Path.GetFileNameWithoutExtension(cmbVideos.SelectedItem.ToString());
                            lblProgress.Text = "Обработка прервана. Частичные результаты сохранены в outputs\\" + stem + ".";
                            btnOpen.Enabled = outputDir != null && Directory.Exists(outputDir);
                        }
                        else
                        {
                            lblProgress.Text = "Обработка завершилась с ошибкой (код " + code + ") — смотрите лог ниже.";
                        }
                    }
                    Action<int> cb = jobOnExit;
                    jobOnExit = null;
                    if (cb != null) cb(code);
                }));
            }
            catch { }
        }

        private void SetBusy(bool busy)
        {
            btnStart.Enabled = !busy;
            btnAnnotate.Enabled = !busy;
            btnDraft.Enabled = !busy;
            btnCheck.Enabled = !busy;
            btnPrepare.Enabled = !busy;
            btnTrain.Enabled = !busy;
            btnEval.Enabled = !busy;
            btnPromote.Enabled = !busy;
            cmbVideos.Enabled = !busy;
            btnRefreshVideos.Enabled = !busy;
            btnAdd.Enabled = !busy;
            grpParams.Enabled = !busy;
            btnStop.Enabled = busy && jobTab == 1;
            btnStopA.Enabled = busy && jobTab == 2;
            btnStopT.Enabled = busy && jobTab == 3;
            if (busy) btnOpen.Enabled = false;
        }

        private static void AppendLog(TextBox box, string line)
        {
            if (box == null) return;
            if (box.TextLength > 400000)
                box.Text = box.Text.Substring(box.TextLength - 200000);
            box.AppendText(line + "\r\n");
            // всегда прокручивать лог к последней строке (иначе новые строки уходят за нижний край)
            box.SelectionStart = box.TextLength;
            if (box.IsHandleCreated) box.ScrollToCaret();
        }

        // ==================================================================
        // Детекция: параметры, оценка, запуск
        // ==================================================================
        private static bool TryParseDouble(string text, out double value)
        {
            string s = (text ?? "").Trim().Replace(',', '.');
            return double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out value);
        }

        private static bool TryParseInt(string text, out int value)
        {
            string s = (text ?? "").Trim();
            return int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out value);
        }

        /// <summary>Проверяет поля и собирает дополнительные ключи detect_wheels.py (только отличающиеся от умолчаний).</summary>
        private bool TryBuildExtraArgs(out string extra, out string error, out TextBox bad)
        {
            extra = "";
            error = null;
            bad = null;
            StringBuilder sb = new StringBuilder();
            CultureInfo inv = CultureInfo.InvariantCulture;

            double conf, iou, minConf, strong;
            int imgsz, minFrames, gap, maxFrames;
            if (!TryParseDouble(txtConf.Text, out conf) || conf <= 0 || conf > 1)
            { error = "conf — число от 0 до 1 (по умолчанию 0.05)."; bad = txtConf; return false; }
            if (!TryParseDouble(txtIou.Text, out iou) || iou <= 0 || iou > 1)
            { error = "iou — число от 0 до 1 (по умолчанию 0.5)."; bad = txtIou; return false; }
            if (!TryParseInt(txtImgsz.Text, out imgsz) || imgsz < 320 || imgsz > 1280 || imgsz % 32 != 0)
            { error = "imgsz — целое 320..1280, кратно 32 (по умолчанию 640)."; bad = txtImgsz; return false; }
            if (!TryParseInt(txtMinFrames.Text, out minFrames) || minFrames < 0 || minFrames > 100000)
            { error = "min-track-frames — целое >= 0 (по умолчанию 12, 0 = без фильтра по длине)."; bad = txtMinFrames; return false; }
            if (!TryParseDouble(txtMinConf.Text, out minConf) || minConf < 0 || minConf > 1)
            { error = "min-track-conf — число от 0 до 1 (по умолчанию 0.50)."; bad = txtMinConf; return false; }
            if (!TryParseDouble(txtStrong.Text, out strong) || strong < 0 || strong > 1)
            { error = "strong-conf — число от 0 до 1 (по умолчанию 0.75)."; bad = txtStrong; return false; }
            if (!TryParseInt(txtGap.Text, out gap) || gap < 0 || gap > 100000)
            { error = "max-gap — целое >= 0 (по умолчанию 15, 0 = без интерполяции)."; bad = txtGap; return false; }
            if (!TryParseInt(txtMaxFrames.Text, out maxFrames) || maxFrames < 0)
            { error = "max-frames — целое >= 0 (0 = все кадры)."; bad = txtMaxFrames; return false; }

            if (Math.Abs(conf - DefConf) > 1e-9) sb.Append(" --conf ").Append(conf.ToString("0.####", inv));
            if (Math.Abs(iou - DefIou) > 1e-9) sb.Append(" --iou ").Append(iou.ToString("0.####", inv));
            if (imgsz != DefImgsz) sb.Append(" --imgsz ").Append(imgsz);
            if (minFrames != DefMinTrackFrames) sb.Append(" --min-track-frames ").Append(minFrames);
            if (Math.Abs(minConf - DefMinTrackConf) > 1e-9) sb.Append(" --min-track-conf ").Append(minConf.ToString("0.####", inv));
            if (Math.Abs(strong - DefStrongConf) > 1e-9) sb.Append(" --strong-conf ").Append(strong.ToString("0.####", inv));
            if (gap != DefMaxGap) sb.Append(" --max-gap ").Append(gap);
            if (maxFrames > 0) sb.Append(" --max-frames ").Append(maxFrames);
            if (!chkTta.Checked) sb.Append(" --no-augment");
            if (chkNoVideo.Checked) sb.Append(" --no-video");
            string msel = cmbModel.SelectedItem == null ? "" : cmbModel.SelectedItem.ToString();
            if (msel != "")
                sb.Append(" --model \"").Append("runs\\train\\").Append(msel).Append("\\weights\\best.pt\"");
            extra = sb.ToString();
            return true;
        }

        private void ResetParams()
        {
            CultureInfo inv = CultureInfo.InvariantCulture;
            txtConf.Text = DefConf.ToString("0.##", inv);
            txtIou.Text = DefIou.ToString("0.##", inv);
            txtImgsz.Text = DefImgsz.ToString(inv);
            txtMinFrames.Text = DefMinTrackFrames.ToString(inv);
            txtMinConf.Text = DefMinTrackConf.ToString("0.##", inv);
            txtStrong.Text = DefStrongConf.ToString("0.##", inv);
            txtGap.Text = DefMaxGap.ToString(inv);
            txtMaxFrames.Text = DefMaxFrames.ToString(inv);
            chkTta.Checked = true;
            chkNoVideo.Checked = false;
            if (jobProc == null) UpdateEstimate();
        }

        private void LoadVideos(string selectPath)
        {
            videoPaths.Clear();
            cmbVideos.Items.Clear();
            if (Directory.Exists(rawDir))
            {
                List<string> files = new List<string>();
                foreach (string f in Directory.GetFiles(rawDir))
                {
                    string ext = Path.GetExtension(f).ToLowerInvariant();
                    if (Array.IndexOf(VideoExts, ext) >= 0) files.Add(f);
                }
                files.Sort(delegate(string a, string b) { return string.Compare(a, b, StringComparison.OrdinalIgnoreCase); });
                foreach (string f in files)
                {
                    videoPaths.Add(f);
                    cmbVideos.Items.Add(Path.GetFileName(f));
                }
            }
            if (videoPaths.Count == 0)
            {
                lblParams.Text = "В папке data\\raw_videos нет видео — нажмите «Добавить видео…».";
                lblEstimate.Text = "Примерное время выполнения: —";
                btnStart.Enabled = jobProc == null;
                return;
            }
            int idx = 0;
            if (selectPath != null)
            {
                int found = videoPaths.FindIndex(delegate(string p) { return string.Equals(p, selectPath, StringComparison.OrdinalIgnoreCase); });
                if (found >= 0) idx = found;
            }
            cmbVideos.SelectedIndex = idx;
            UpdateEstimate();
        }

        private void AddVideo()
        {
            if (jobProc != null) return;
            using (OpenFileDialog dlg = new OpenFileDialog())
            {
                dlg.Title = "Выберите видео для добавления в data\\raw_videos";
                dlg.Filter = "Видео|*.mp4;*.avi;*.mov;*.mkv;*.webm;*.m4v;*.wmv|Все файлы|*.*";
                if (dlg.ShowDialog(this) != DialogResult.OK) return;
                string src = dlg.FileName;
                string dst = Path.Combine(rawDir, Path.GetFileName(src));
                try
                {
                    if (!Directory.Exists(rawDir)) Directory.CreateDirectory(rawDir);
                    if (!string.Equals(Path.GetFullPath(src), Path.GetFullPath(dst), StringComparison.OrdinalIgnoreCase))
                    {
                        if (File.Exists(dst))
                        {
                            if (MessageBox.Show("Файл с таким именем уже есть в data\\raw_videos. Заменить?",
                                    "Добавить видео", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return;
                            File.Copy(src, dst, true);
                        }
                        else
                        {
                            File.Copy(src, dst);
                        }
                    }
                    LoadVideos(dst);
                }
                catch (Exception ex)
                {
                    MessageBox.Show("Не удалось добавить видео: " + ex.Message, "Добавить видео",
                        MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
            }
        }

        private void UpdateEstimate()
        {
            int idx = cmbVideos.SelectedIndex;
            if (idx < 0 || idx >= videoPaths.Count)
            {
                lblEstimate.Text = "Примерное время выполнения: —";
                lblParams.Text = "";
                return;
            }
            string extra, err;
            TextBox bad;
            if (!TryBuildExtraArgs(out extra, out err, out bad))
            {
                lblEstimate.Text = "Примерное время выполнения: — (поправьте параметры: " + err + ")";
                return;
            }
            string path = videoPaths[idx];
            int my = ++estimateSeq;
            lblEstimate.Text = "Примерное время выполнения: считаю…";
            lblParams.Text = "";
            ThreadPool.QueueUserWorkItem(delegate
            {
                string header = RunEstimate(path, extra);
                try
                {
                    if (!IsDisposed) BeginInvoke(new Action(delegate { ApplyEstimate(my, header); }));
                }
                catch { }
            });
        }

        private string RunEstimate(string videoPath, string extra)
        {
            try
            {
                ProcessStartInfo psi = MakePythonInfo("scripts\\detect_wheels.py --source \"" + videoPath + "\" --estimate-only" + extra);
                using (Process p = Process.Start(psi))
                {
                    string text = p.StandardOutput.ReadToEnd();
                    p.StandardError.ReadToEnd();
                    if (!p.WaitForExit(60000)) { try { p.Kill(); } catch { } }
                    return text;
                }
            }
            catch (Exception ex)
            {
                return "ОШИБКА: " + ex.Message;
            }
        }

        private void ApplyEstimate(int seq, string header)
        {
            if (seq != estimateSeq) return;
            if (header == null || header.StartsWith("ОШИБКА"))
            {
                lblEstimate.Text = "Примерное время выполнения: не удалось оценить";
                lblParams.Text = "Проверьте, что .venv\\Scripts\\python.exe на месте (см. раздел 11 инструкции).";
                return;
            }
            Match m = EstimateRe.Match(header);
            if (m.Success)
                lblEstimate.Text = "Примерное время выполнения: ~" + m.Groups[1].Value + " мин (" + m.Groups[2].Value + ")";
            else
                lblEstimate.Text = "Примерное время выполнения: —";
            string par = null;
            foreach (string raw in header.Split('\n'))
            {
                string line = raw.Trim();
                if (line.StartsWith("Параметры:"))
                {
                    par = line.Substring("Параметры:".Length).Trim();
                    break;
                }
            }
            string msel = cmbModel.SelectedItem == null ? "" : cmbModel.SelectedItem.ToString();
            string modelPart = "Модель: " + (msel == "" ? "по умолчанию (yolo11n_640)" : msel);
            lblParams.Text = par == null ? modelPart : (modelPart + "  |  Параметры видео: " + par);
            if (jobProc == null)
            {
                txtLog.Clear();
                txtLog.Text = header.Replace("\r\n", "\n").Replace("\n", "\r\n");
                txtLog.SelectionStart = txtLog.Text.Length;
                txtLog.ScrollToCaret();
            }
        }

        private void StartDetect()
        {
            if (jobProc != null && !jobProc.HasExited) return;
            int idx = cmbVideos.SelectedIndex;
            if (idx < 0 || idx >= videoPaths.Count)
            {
                MessageBox.Show("Сначала выберите видео в списке.", "Детекция",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            if (!File.Exists(pythonExe))
            {
                MessageBox.Show("Не найден " + pythonExe + "\nПроверьте окружение (.venv) — раздел 11 инструкции.",
                    "Детекция", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            string extra, err;
            TextBox bad;
            if (!TryBuildExtraArgs(out extra, out err, out bad))
            {
                MessageBox.Show("Проверьте параметры: " + err, "Детекция",
                    MessageBoxButtons.OK, MessageBoxIcon.Warning);
                if (bad != null) { bad.Focus(); bad.SelectAll(); }
                return;
            }
            string video = videoPaths[idx];
            string stem = Path.GetFileNameWithoutExtension(video);
            outputDir = Path.Combine(Path.Combine(root, "outputs"), stem);
            try { if (File.Exists(stopFlag)) File.Delete(stopFlag); } catch { }

            StringBuilder args = new StringBuilder();
            args.Append("scripts\\detect_wheels.py --source \"").Append(video).Append("\"");
            args.Append(" --stop-file \"").Append(stopFlag).Append("\"");
            args.Append(extra);

            string msel = cmbModel.SelectedItem == null ? "" : cmbModel.SelectedItem.ToString();
            string modelTxt = msel == "" ? "по умолчанию (yolo11n_640)" : msel;

            txtLog.Clear();
            AppendLog(txtLog, "Модель: " + modelTxt);
            AppendLog(txtLog, "Запуск: scripts\\detect_wheels.py --source \"" + Path.GetFileName(video) + "\"" + extra);
            AppendLog(txtLog, "");
            prg.Value = 0;
            lblProgress.Text = "Запуск (модель: " + modelTxt + ")…";
            StartJob(args.ToString(), stopFlag, "детекция: " + Path.GetFileName(video), txtLog, 1, null);
        }

        private void OpenResults()
        {
            if (outputDir != null && Directory.Exists(outputDir))
            {
                try { Process.Start("explorer.exe", "\"" + outputDir + "\""); }
                catch { }
            }
        }

        // ==================================================================
        // Разметка: черновики и аннотатор
        // ==================================================================
        private string ScopeArgs(bool forDraft)
        {
            if (rVideo.Checked)
            {
                string vid = cmbVideo.SelectedItem == null ? "" : cmbVideo.SelectedItem.ToString();
                if (vid == "") return null;
                return "--video " + vid;
            }
            if (rPilot.Checked) return "--all --pilot";
            if (rExtra.Checked) return "--all --list data\\extra_frames.txt";
            if (rExtraYt.Checked) return "--all --list data\\extra_frames_yt.txt";
            return "--all";
        }

        private string DraftArgs()
        {
            if (rVideo.Checked) return null;
            if (rPilot.Checked) return "--pilot";
            if (rExtra.Checked) return "--list data\\extra_frames.txt";
            if (rExtraYt.Checked) return "--list data\\extra_frames_yt.txt";
            return ""; // все неразмеченные
        }

        private void StartDraft()
        {
            string args = DraftArgs();
            if (args == null)
            {
                MessageBox.Show("Черновики для одного ролика не поддерживаются — выберите список или «Все неразмеченные».",
                    "Разметка", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            lblAnnotStatus.Text = "Создаю черновики моделью (predraft_labels.py)…";
            StartJob("scripts\\predraft_labels.py " + args, "", "черновики модели", txtLogA, 2, delegate(int code)
            {
                lblAnnotStatus.Text = code == 0 ? "Черновики готовы. Откройте аннотатор." : "Черновики завершились с ошибкой — смотрите лог.";
                RefreshInfo();
            });
        }

        private void StartAnnotate()
        {
            string scope = ScopeArgs(false);
            if (scope == null)
            {
                MessageBox.Show("Выберите ролик в списке.", "Разметка", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            lblAnnotStatus.Text = "Аннотатор запущен (окно OpenCV). Для выхода нажмите Q в окне аннотатора.";
            StartJob("scripts\\annotate.py " + scope, "", "аннотатор", txtLogA, 2, delegate(int code)
            {
                lblAnnotStatus.Text = "Аннотатор закрыт (код " + code + ").";
                RefreshInfo();
            });
        }

        // ==================================================================
        // Дообучение
        // ==================================================================
        private void StartTrain()
        {
            string name = txtName.Text.Trim();
            if (name == "" || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            {
                MessageBox.Show("Укажите корректное имя запуска (имя папки в runs\\train), напр. yolo11n_640_b4.",
                    "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            int epochs, batch, imgsz;
            if (!TryParseInt(txtEpochs.Text, out epochs) || epochs < 1 || epochs > 1000)
            {
                MessageBox.Show("epochs — целое от 1 до 1000.", "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            if (!TryParseInt(txtBatch.Text, out batch) || batch < 1 || batch > 64)
            {
                MessageBox.Show("batch — целое от 1 до 64.", "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            if (!TryParseInt(txtImgszTrain.Text, out imgsz) || imgsz < 320 || imgsz > 1280 || imgsz % 32 != 0)
            {
                MessageBox.Show("imgsz — целое 320..1280, кратно 32.", "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            string runDir = Path.Combine(Path.Combine(Path.Combine(root, "runs"), "train"), name);
            if (chkResume.Checked)
            {
                if (!File.Exists(Path.Combine(runDir, "weights", "last.pt")))
                {
                    MessageBox.Show("Нет чекпоинта для продолжения: " + runDir + "\\weights\\last.pt",
                        "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                if (name == "yolo11n_640")
                {
                    MessageBox.Show("Продолжать обучение прямо в yolo11n_640 не рекомендуется: на время обучения основная модель будет меняться. Лучше продолжите запуск с его собственным именем, а потом «Сделать основной».",
                        "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
            }
            else if (Directory.Exists(runDir))
            {
                if (MessageBox.Show("Папка " + runDir + " уже существует и будет ПЕРЕЗАПИСАНА (exist_ok). Продолжить?",
                        "Дообучение", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return;
            }
            if (MessageBox.Show("Обучение занимает часы (~88 с/эпоха на GTX 970, до " + epochs + " эпох с ранней остановкой). "
                + "Компьютер должен оставаться включённым. Можно свернуть окно. Продолжить?",
                "Дообучение", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return;

            string args = "scripts\\train.py --name " + name + " --epochs " + epochs
                + " --batch " + batch + " --imgsz " + imgsz + (chkResume.Checked ? " --resume" : "");
            lblTrainStatus.Text = "Обучение «" + name + "»… (лог ниже, прогресс по эпохам)";
            StartJob(args, "", "обучение " + name, txtLogT, 3, delegate(int code)
            {
                lblTrainStatus.Text = code == 0
                    ? "Обучение завершено: runs\\train\\" + name + "\\weights\\best.pt. Оцените её и при желании «Сделать основной»."
                    : "Обучение завершилось с ошибкой/прервано (есть weights\\last.pt — можно продолжить).";
                RefreshInfo();
            });
        }

        private void StartEval()
        {
            string name = cmbRunModel.SelectedItem == null ? "" : cmbRunModel.SelectedItem.ToString();
            if (name == "")
            {
                MessageBox.Show("Выберите модель (папку в runs\\train).", "Дообучение",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            string best = Path.Combine(Path.Combine(Path.Combine(Path.Combine(root, "runs"), "train"), name), "weights", "best.pt");
            if (!File.Exists(best))
            {
                MessageBox.Show("Нет " + best, "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            string split = cmbEvalSplit.SelectedItem == null ? "test" : cmbEvalSplit.SelectedItem.ToString();
            lblTrainStatus.Text = "Оценка «" + name + "» на " + split + "…";
            StartJob("scripts\\evaluate.py --model \"" + best + "\" --split " + split, "", "оценка " + name, txtLogT, 3, delegate(int code)
            {
                if (code == 0)
                {
                    string txt = txtLogT.Text;
                    Match mv = ValRe.Match(txt);
                    Match mf = F1Re.Match(txt);
                    string status = "Оценка «" + name + "» (" + split + ") завершена.";
                    if (mv.Success) status += "  mAP50=" + mv.Groups[1].Value + ", mAP50-95=" + mv.Groups[2].Value;
                    if (mf.Success) status += "  |  P=" + mf.Groups[1].Value + ", R=" + mf.Groups[2].Value + ", F1=" + mf.Groups[3].Value;
                    lblTrainStatus.Text = status;
                }
                else
                {
                    lblTrainStatus.Text = "Оценка завершилась с ошибкой — смотрите лог.";
                }
            });
        }

        private void PromoteModel()
        {
            if (jobProc != null && !jobProc.HasExited) return;
            string name = cmbRunModel.SelectedItem == null ? "" : cmbRunModel.SelectedItem.ToString();
            if (name == "")
            {
                MessageBox.Show("Выберите модель (папку в runs\\train).", "Дообучение",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            if (name == "yolo11n_640")
            {
                MessageBox.Show("Эта модель уже основная (runs\\train\\yolo11n_640).",
                    "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            string trainRoot = Path.Combine(Path.Combine(root, "runs"), "train");
            string selDir = Path.Combine(trainRoot, name);
            string best = Path.Combine(selDir, "weights", "best.pt");
            if (!File.Exists(best))
            {
                MessageBox.Show("В " + selDir + " нет weights\\best.pt — выберите завершённый запуск.",
                    "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            if (MessageBox.Show("Сделать «" + name + "» основной моделью?\n\n"
                + "Текущая yolo11n_640 будет переименована в yolo11n_640_prev_<дата/время>,\n"
                + "новая станет yolo11n_640, а её best.pt скопируется в dist\\model\\best.pt.\n"
                + "Все скрипты и лаунчер сразу начнут использовать новую модель.",
                "Дообучение", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return;
            try
            {
                string mainDir = Path.Combine(trainRoot, "yolo11n_640");
                if (Directory.Exists(mainDir))
                {
                    string backup = Path.Combine(trainRoot, "yolo11n_640_prev_" + DateTime.Now.ToString("yyyyMMdd_HHmm"));
                    Directory.Move(mainDir, backup);
                }
                Directory.Move(selDir, mainDir);
                string modelDir = Path.Combine(Path.Combine(root, "dist"), "model");
                Directory.CreateDirectory(modelDir);
                File.Copy(best, Path.Combine(modelDir, "best.pt"), true);
                lblTrainStatus.Text = "Готово: «" + name + "» теперь основная (yolo11n_640), dist\\model\\best.pt обновлён.";
                MessageBox.Show("Готово. Новая основная модель: runs\\train\\yolo11n_640", "Дообучение",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                RefreshInfo();
            }
            catch (Exception ex)
            {
                MessageBox.Show("Не удалось переименовать: " + ex.Message + "\nЗакройте программы, использующие модель, и попробуйте снова.",
                    "Дообучение", MessageBoxButtons.OK, MessageBoxIcon.Error);
                RefreshInfo();
            }
        }

        // ==================================================================
        // Самопроверка (detect_wheels.exe --selftest report.txt)
        // ==================================================================
        internal static int SelfTest(string rootDir, string reportPath)
        {
            StringBuilder sb = new StringBuilder();
            bool ok = true;
            try
            {
                using (MainForm f = new MainForm(rootDir))
                {
                    string extra, err;
                    TextBox bad;
                    bool r;

                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    if (!(r && extra == "")) ok = false;
                    sb.AppendLine((r && extra == "" ? "ok   " : "FAIL ") + "defaults: валидны, аргументов нет :: '" + extra + "' err=" + err);

                    f.txtConf.Text = "0,1";
                    f.txtIou.Text = "0.6";
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c2 = r && extra.Contains("--conf 0.1") && extra.Contains("--iou 0.6");
                    if (!c2) ok = false;
                    sb.AppendLine((c2 ? "ok   " : "FAIL ") + "conf с запятой + iou :: " + extra);

                    f.ResetParams();
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c3 = r && extra == "";
                    if (!c3) ok = false;
                    sb.AppendLine((c3 ? "ok   " : "FAIL ") + "сброс к умолчаниям :: " + extra);

                    f.txtImgsz.Text = "960";
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c4 = r && extra.Contains("--imgsz 960");
                    if (!c4) ok = false;
                    sb.AppendLine((c4 ? "ok   " : "FAIL ") + "imgsz 960 :: " + extra);

                    f.txtImgsz.Text = "900";
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c5 = !r && bad == f.txtImgsz;
                    if (!c5) ok = false;
                    sb.AppendLine((c5 ? "ok   " : "FAIL ") + "imgsz 900 отклонён :: " + err);

                    f.ResetParams();
                    f.txtConf.Text = "abc";
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c6 = !r && bad == f.txtConf;
                    if (!c6) ok = false;
                    sb.AppendLine((c6 ? "ok   " : "FAIL ") + "conf abc отклонён :: " + err);

                    f.ResetParams();
                    f.chkTta.Checked = false;
                    f.chkNoVideo.Checked = true;
                    f.txtMinFrames.Text = "15";
                    f.txtMinConf.Text = "0.55";
                    f.txtStrong.Text = "0.8";
                    f.txtGap.Text = "0";
                    f.txtMaxFrames.Text = "300";
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c7 = r && extra.Contains("--min-track-frames 15") && extra.Contains("--min-track-conf 0.55")
                        && extra.Contains("--strong-conf 0.8") && extra.Contains("--max-gap 0") && extra.Contains("--max-frames 300")
                        && extra.Contains("--no-augment") && extra.Contains("--no-video");
                    if (!c7) ok = false;
                    sb.AppendLine((c7 ? "ok   " : "FAIL ") + "все ключи :: " + extra);

                    f.ResetParams();
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c8 = r && extra == "";
                    if (!c8) ok = false;
                    sb.AppendLine((c8 ? "ok   " : "FAIL ") + "повторный сброс :: " + extra);

                    f.txtMaxFrames.Text = "-5";
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c9 = !r && bad == f.txtMaxFrames;
                    if (!c9) ok = false;
                    sb.AppendLine((c9 ? "ok   " : "FAIL ") + "max-frames -5 отклонён :: " + err);

                    // охваты разметки
                    f.cmbVideo.Items.Add("test_video");
                    f.rVideo.Checked = true;
                    f.cmbVideo.SelectedIndex = 0;
                    string sVid = f.ScopeArgs(false);
                    bool c10 = sVid != null && sVid.StartsWith("--video ");
                    if (!c10) ok = false;
                    sb.AppendLine((c10 ? "ok   " : "FAIL ") + "охват: один ролик :: " + sVid);

                    f.rAll.Checked = true;
                    string sAll = f.ScopeArgs(false);
                    bool c11 = sAll == "--all" && f.DraftArgs() == "";
                    if (!c11) ok = false;
                    sb.AppendLine((c11 ? "ok   " : "FAIL ") + "охват: все неразмеченные :: " + sAll);

                    f.rExtra.Checked = true;
                    string sEx = f.ScopeArgs(false);
                    bool c12 = sEx == "--all --list data\\extra_frames.txt" && f.DraftArgs() == "--list data\\extra_frames.txt";
                    if (!c12) ok = false;
                    sb.AppendLine((c12 ? "ok   " : "FAIL ") + "охват: батч 2 :: " + sEx);

                    // выбор модели
                    f.ResetParams();
                    f.cmbModel.Items.Add("yolo11n_640");
                    f.cmbModel.SelectedIndex = 0;
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c13 = r && extra.Contains("--model \"runs\\train\\yolo11n_640\\weights\\best.pt\"");
                    if (!c13) ok = false;
                    sb.AppendLine((c13 ? "ok   " : "FAIL ") + "выбор модели :: " + extra);

                    f.cmbModel.SelectedIndex = -1;
                    r = f.TryBuildExtraArgs(out extra, out err, out bad);
                    bool c14 = r && !extra.Contains("--model");
                    if (!c14) ok = false;
                    sb.AppendLine((c14 ? "ok   " : "FAIL ") + "без выбранной модели ключ не передаётся :: " + extra);

                    // сводка проекта: скрипт должен вернуть валидный JSON
                    string json = RunProjectInfoSync(rootDir);
                    Dictionary<string, object> inf = TryParseInfo(json);
                    bool c15 = inf != null && ToInt(Get(inf, "labeled_frames")) > 0 && AsDict(Get(inf, "model")) != null;
                    if (!c15) ok = false;
                    sb.AppendLine((c15 ? "ok   " : "FAIL ") + "project_info.py вернул валидную сводку :: "
                        + (inf != null ? "кадров=" + ToInt(Get(inf, "labeled_frames")) : "parse error"));

                    // лог: каждая новая строка оставляет каретку в конце (автоскролл вниз)
                    TextBox tb = new TextBox();
                    tb.Multiline = true;
                    for (int i = 0; i < 50; i++) AppendLog(tb, "строка " + i);
                    bool c16 = tb.SelectionStart == tb.TextLength && tb.Text.Contains("строка 49");
                    if (!c16) ok = false;
                    sb.AppendLine((c16 ? "ok   " : "FAIL ") + "AppendLog прокручивает к концу :: SelectionStart=" + tb.SelectionStart + " TextLength=" + tb.TextLength);

                    // выбранная модель видна в строке параметров и в верхней сводке
                    f.cmbModel.Items.Add("yolo11n_960_b4");
                    f.cmbModel.SelectedIndex = 0;
                    f.ApplyEstimate(f.estimateSeq, "Параметры: 640x480, 25.00 fps, 100 кадров, 4.0 с\nОценка   : ~0.1 мин (0:06) — этап 1\n");
                    bool c17 = f.lblParams.Text.StartsWith("Модель: yolo11n_640");
                    if (!c17) ok = false;
                    sb.AppendLine((c17 ? "ok   " : "FAIL ") + "модель в строке параметров :: " + f.lblParams.Text);

                    f.summaryBase = "СВОДКА";
                    f.cmbModel.SelectedIndex = 1;
                    f.RefreshSummaryModel();
                    bool c18 = f.lblSummary.Text.Contains("В прогоне выбрана модель: yolo11n_960_b4");
                    if (!c18) ok = false;
                    sb.AppendLine((c18 ? "ok   " : "FAIL ") + "выбранная модель в сводке :: " + f.lblSummary.Text);
                }
            }
            catch (Exception ex)
            {
                ok = false;
                sb.AppendLine("FAIL exception: " + ex);
            }
            if (reportPath != null)
            {
                try { File.WriteAllText(reportPath, sb.ToString(), new UTF8Encoding(false)); } catch { }
            }
            return ok ? 0 : 1;
        }
    }
}
