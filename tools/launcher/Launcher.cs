// Графический лаунчер для scripts/detect_wheels.py (Windows Forms, .NET Framework 4.x).
// Собирается встроенным компилятором C#: scripts/build_launcher.py -> dist/detect_wheels.exe
//
// Что делает:
//   - показывает список видео из data\raw_videos (можно добавить свой файл);
//   - при выборе видео показывает его параметры и примерное время обработки;
//   - даёт менять параметры обработки на каждый прогон (conf, iou, imgsz, фильтр треков,
//     интерполяция, лимит кадров, TTA, без видео); по умолчанию — как в detect_wheels.py;
//   - запускает detect_wheels.py и показывает ход обработки (%, ETA, лог);
//   - кнопка «Остановить» аккуратно прерывает обработку и сохраняет частичные результаты.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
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
                    "Запуск обработки колёс", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            // служебный самоконтроль логики параметров без показа окна:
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
        private readonly string pythonExe;
        private readonly string stopFlag;
        private readonly List<string> videoPaths = new List<string>();

        private ComboBox cmbVideos;
        private Button btnRefresh, btnAdd, btnStart, btnStop, btnOpen, btnReset;
        private GroupBox grpParams;
        private CheckBox chkTta, chkNoVideo;
        private TextBox txtConf, txtIou, txtImgsz, txtMinFrames, txtMinConf, txtStrong, txtGap, txtMaxFrames;
        private Label lblEstimate, lblProgress, lblParams, lblPick;
        private ProgressBar prg;
        private TextBox txtLog;

        private Process proc;
        private int estimateSeq;
        private string outputDir;
        private bool running;

        public MainForm(string root)
        {
            this.root = root;
            rawDir = Path.Combine(Path.Combine(root, "data"), "raw_videos");
            pythonExe = Path.Combine(Path.Combine(Path.Combine(root, ".venv"), "Scripts"), "python.exe");
            stopFlag = Path.Combine(Path.GetTempPath(), "heli_wheels_stop.flag");

            Text = "Обработка видео посадки вертолёта — поиск колёс";
            ClientSize = new Size(960, 780);
            MinimumSize = new Size(840, 680);
            StartPosition = FormStartPosition.CenterScreen;
            Font = new Font("Segoe UI", 9.5f);
            AutoScaleMode = AutoScaleMode.Font;

            ToolTip tip = new ToolTip();
            tip.AutoPopDelay = 20000;
            tip.InitialDelay = 350;
            tip.ReshowDelay = 200;
            tip.ShowAlways = true;

            lblPick = new Label();
            lblPick.Text = "Видео из папки data\\raw_videos:";
            lblPick.Location = new Point(14, 14);
            lblPick.AutoSize = true;
            Controls.Add(lblPick);

            cmbVideos = new ComboBox();
            cmbVideos.DropDownStyle = ComboBoxStyle.DropDownList;
            cmbVideos.Location = new Point(14, 40);
            cmbVideos.Size = new Size(680, 26);
            cmbVideos.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            cmbVideos.SelectedIndexChanged += delegate { UpdateEstimate(); };
            Controls.Add(cmbVideos);

            btnRefresh = new Button();
            btnRefresh.Text = "Обновить";
            btnRefresh.Location = new Point(704, 38);
            btnRefresh.Size = new Size(104, 28);
            btnRefresh.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnRefresh.Click += delegate { LoadVideos(null); };
            Controls.Add(btnRefresh);

            btnAdd = new Button();
            btnAdd.Text = "Добавить видео…";
            btnAdd.Location = new Point(814, 38);
            btnAdd.Size = new Size(112, 28);
            btnAdd.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnAdd.Click += delegate { AddVideo(); };
            Controls.Add(btnAdd);

            lblParams = new Label();
            lblParams.Text = "";
            lblParams.Location = new Point(14, 76);
            lblParams.Size = new Size(932, 20);
            lblParams.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            lblParams.ForeColor = Color.DimGray;
            Controls.Add(lblParams);

            lblEstimate = new Label();
            lblEstimate.Text = "Примерное время выполнения: —";
            lblEstimate.Location = new Point(14, 98);
            lblEstimate.Size = new Size(932, 20);
            lblEstimate.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            lblEstimate.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            Controls.Add(lblEstimate);

            // ---- Параметры обработки (на каждый прогон; по умолчанию — как в detect_wheels.py) ----
            grpParams = new GroupBox();
            grpParams.Text = "Параметры обработки на этот прогон (по умолчанию — рекомендуемые; меняйте при необходимости)";
            grpParams.Location = new Point(14, 124);
            grpParams.Size = new Size(932, 160);
            grpParams.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(grpParams);

            int x1 = 12, x2 = 240, x3 = 468, x4 = 696;
            txtConf = AddParamField(grpParams, tip, "conf (порог детекций)", DefConf, x1, 22,
                "Порог уверенности детекций, 0..1. По умолчанию 0.05: слабые детекции 0.05..0.20 " +
                "продолжают уже существующие треки, а новые треки заводятся от new_track_thresh трекера. " +
                "Больше — меньше ложных, но можно потерять мелкие/слабые колёса.");
            txtIou = AddParamField(grpParams, tip, "iou (порог NMS)", DefIou, x2, 22,
                "Порог IoU для подавления перекрывающихся боксов (NMS), 0..1. По умолчанию 0.5. " +
                "Меньше — сильнее подавляет перекрытия, больше — оставляет больше соседних боксов.");
            txtImgsz = AddParamField(grpParams, tip, "imgsz (размер входа)", DefImgsz, x3, 22,
                "Размер входа сети: целое 320..1280, кратно 32. По умолчанию 640. " +
                "960 — лучше на мелких колёсах, но примерно в 2.25 раза медленнее (оценка времени это учитывает).");
            txtMinFrames = AddParamField(grpParams, tip, "min-track-frames (кадров)", DefMinTrackFrames, x4, 22,
                "Сколько кадров трек должен продержаться, чтобы считаться колесом. По умолчанию 12. " +
                "0 — фильтр по длине выключен. Больше — меньше коротких ложных треков, но можно потерять короткие появления колёс.");

            txtMinConf = AddParamField(grpParams, tip, "min-track-conf (медиана)", DefMinTrackConf, x1, 74,
                "Минимальная медианная уверенность трека, 0..1. По умолчанию 0.50. " +
                "Меньше (напр. 0.45) — больше слабых колёс, больше — чище, но пропадают боковые колёса.");
            txtStrong = AddParamField(grpParams, tip, "strong-conf (сильный пик)", DefStrongConf, x2, 74,
                "Если у трека был хотя бы один кадр с conf >= этого порога, трек остаётся даже при низкой медиане " +
                "(для мелких/средних bbox; крупные проверяются отдельно). По умолчанию 0.75.");
            txtGap = AddParamField(grpParams, tip, "max-gap (кадров)", DefMaxGap, x3, 74,
                "Максимальный пропуск (кадров) внутри трека, который заполняется линейной интерполяцией. " +
                "По умолчанию 15. 0 — интерполяция выключена.");
            txtMaxFrames = AddParamField(grpParams, tip, "max-frames (0 = все)", DefMaxFrames, x4, 74,
                "Обработать только первые N кадров видео (для быстрой проверки параметров). 0 — все кадры.");

            chkTta = new CheckBox();
            chkTta.Text = "TTA: точнее на мелких колёсах, но примерно вдвое медленнее";
            chkTta.Checked = true;
            chkTta.Location = new Point(12, 124);
            chkTta.Size = new Size(420, 26);
            tip.SetToolTip(chkTta, "Test-time augmentation: инференс с несколькими преобразованиями кадра. " +
                "Включено по умолчанию для файлов (выше recall на мелких колёсах, ~2x медленнее). " +
                "Снять — быстрее, но чуть меньше находок.");
            grpParams.Controls.Add(chkTta);

            chkNoVideo = new CheckBox();
            chkNoVideo.Text = "не сохранять размеченное видео (быстрее, только CSV/meta)";
            chkNoVideo.Checked = false;
            chkNoVideo.Location = new Point(440, 124);
            chkNoVideo.Size = new Size(360, 26);
            tip.SetToolTip(chkNoVideo, "Не писать <имя>_annotated.mp4 (второй проход): экономит ~10-15% времени " +
                "и место на диске. CSV с координатами и meta.json всё равно сохраняются.");
            grpParams.Controls.Add(chkNoVideo);

            btnReset = new Button();
            btnReset.Text = "Сбросить к умолчаниям";
            btnReset.Location = new Point(784, 122);
            btnReset.Size = new Size(136, 28);
            btnReset.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            tip.SetToolTip(btnReset, "Вернуть все поля и флажки к значениям по умолчанию (как в detect_wheels.py).");
            btnReset.Click += delegate { ResetParams(); };
            grpParams.Controls.Add(btnReset);

            btnStart = new Button();
            btnStart.Text = "▶  Запустить обработку";
            btnStart.Location = new Point(14, 296);
            btnStart.Size = new Size(220, 36);
            btnStart.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            btnStart.Click += delegate { StartRun(); };
            Controls.Add(btnStart);

            btnStop = new Button();
            btnStop.Text = "■  Остановить (сохранить частично)";
            btnStop.Location = new Point(244, 296);
            btnStop.Size = new Size(260, 36);
            btnStop.Enabled = false;
            btnStop.Click += delegate { StopRun(); };
            Controls.Add(btnStop);

            btnOpen = new Button();
            btnOpen.Text = "Открыть папку результатов";
            btnOpen.Location = new Point(686, 296);
            btnOpen.Size = new Size(260, 36);
            btnOpen.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnOpen.Enabled = false;
            btnOpen.Click += delegate { OpenResults(); };
            Controls.Add(btnOpen);

            prg = new ProgressBar();
            prg.Location = new Point(14, 342);
            prg.Size = new Size(932, 20);
            prg.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            prg.Minimum = 0;
            prg.Maximum = 100;
            Controls.Add(prg);

            lblProgress = new Label();
            lblProgress.Text = "Готов к запуску. Выберите видео и нажмите «Запустить обработку».";
            lblProgress.Location = new Point(14, 366);
            lblProgress.Size = new Size(932, 20);
            lblProgress.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(lblProgress);

            txtLog = new TextBox();
            txtLog.Multiline = true;
            txtLog.ReadOnly = true;
            txtLog.ScrollBars = ScrollBars.Both;
            txtLog.WordWrap = false;
            txtLog.Font = new Font("Consolas", 9.5f);
            txtLog.Location = new Point(14, 394);
            txtLog.Size = new Size(932, 372);
            txtLog.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(txtLog);

            // смена TTA / «без видео» / imgsz / лимита кадров сразу пересчитывает оценку времени
            EventHandler onEst = delegate { if (!running) UpdateEstimate(); };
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

            Load += delegate { LoadVideos(null); };
            FormClosing += delegate(object s, FormClosingEventArgs e)
            {
                if (running && proc != null && !proc.HasExited)
                {
                    if (MessageBox.Show("Обработка ещё идёт. Прервать её и сохранить частичные результаты?",
                            "Обработка колёс", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
                    {
                        e.Cancel = true;
                        return;
                    }
                    try { File.WriteAllText(stopFlag, "stop"); } catch { }
                    try { proc.WaitForExit(15000); } catch { }
                }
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

        /// <summary>Самоконтроль логики параметров без показа окна (detect_wheels.exe --selftest report.txt).</summary>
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

        // ---------- параметры прогона ----------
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
            if (!running) UpdateEstimate();
        }

        // ---------- список видео ----------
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
                UpdateButtons();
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
            if (running) return;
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

        // ---------- оценка времени ----------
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
            return psi;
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
            lblParams.Text = par == null ? "" : ("Параметры видео: " + par);
            if (!running) ShowLog(header.Replace("\r\n", "\n") + "\n");
        }

        // ---------- запуск / остановка ----------
        private void ShowLog(string text)
        {
            txtLog.Clear();
            txtLog.Text = text.Replace("\r\n", "\n").Replace("\n", "\r\n");
            txtLog.SelectionStart = txtLog.Text.Length;
            txtLog.ScrollToCaret();
        }

        private void AppendLog(string line)
        {
            if (txtLog.TextLength > 400000)
            {
                txtLog.Text = txtLog.Text.Substring(txtLog.TextLength - 200000);
            }
            txtLog.AppendText(line + "\r\n");
        }

        private void StartRun()
        {
            if (running) return;
            int idx = cmbVideos.SelectedIndex;
            if (idx < 0 || idx >= videoPaths.Count)
            {
                MessageBox.Show("Сначала выберите видео в списке.", "Обработка колёс",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            if (!File.Exists(pythonExe))
            {
                MessageBox.Show("Не найден " + pythonExe + "\nПроверьте окружение (.venv) — раздел 11 инструкции.",
                    "Обработка колёс", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            string extra, err;
            TextBox bad;
            if (!TryBuildExtraArgs(out extra, out err, out bad))
            {
                MessageBox.Show("Проверьте параметры: " + err, "Обработка колёс",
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

            txtLog.Clear();
            AppendLog("Запуск: scripts\\detect_wheels.py --source \"" + Path.GetFileName(video) + "\"" + extra);
            AppendLog("");
            prg.Value = 0;
            lblProgress.Text = "Запуск…";
            try
            {
                Process p = new Process();
                p.StartInfo = MakePythonInfo(args.ToString());
                p.EnableRaisingEvents = true;
                p.OutputDataReceived += delegate(object s, DataReceivedEventArgs e) { OnLine(e.Data); };
                p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
                {
                    if (e.Data != null) OnLine("[stderr] " + e.Data);
                };
                p.Exited += delegate { OnProcExited(); };
                proc = p;
                SetRunning(true);
                p.Start();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
            }
            catch (Exception ex)
            {
                SetRunning(false);
                lblProgress.Text = "Не удалось запустить обработку.";
                MessageBox.Show("Не удалось запустить: " + ex.Message, "Обработка колёс",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void StopRun()
        {
            if (!running || proc == null) return;
            try { File.WriteAllText(stopFlag, "stop"); } catch { }
            btnStop.Enabled = false;
            lblProgress.Text = "Останавливаю: сохраняю частичные результаты (CSV, meta, частичное видео)…";
        }

        private void OnLine(string line)
        {
            if (line == null) return;
            try
            {
                if (!IsDisposed) BeginInvoke(new Action<string>(HandleLine), line);
            }
            catch { }
        }

        private void HandleLine(string line)
        {
            AppendLog(line);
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

        private void OnProcExited()
        {
            try
            {
                if (!IsDisposed) BeginInvoke(new Action(FinishRun));
            }
            catch { }
        }

        private void FinishRun()
        {
            int code = -1;
            try
            {
                if (proc != null)
                {
                    proc.WaitForExit();
                    code = proc.ExitCode;
                }
            }
            catch { }
            proc = null;
            SetRunning(false);
            string stem = cmbVideos.SelectedItem == null ? "" : Path.GetFileNameWithoutExtension(cmbVideos.SelectedItem.ToString());
            if (code == 0)
            {
                prg.Value = 100;
                lblProgress.Text = "Готово. Результаты в outputs\\" + stem + " (видео, CSV, meta).";
            }
            else if (code == 130)
            {
                lblProgress.Text = "Обработка прервана. Частичные результаты сохранены в outputs\\" + stem + ".";
            }
            else
            {
                lblProgress.Text = "Обработка завершилась с ошибкой (код " + code + ") — смотрите лог ниже.";
            }
            btnOpen.Enabled = outputDir != null && Directory.Exists(outputDir);
        }

        private void SetRunning(bool value)
        {
            running = value;
            cmbVideos.Enabled = !value;
            btnRefresh.Enabled = !value;
            btnAdd.Enabled = !value;
            grpParams.Enabled = !value;
            btnStart.Enabled = !value;
            btnStop.Enabled = value;
            if (value) btnOpen.Enabled = false;
        }

        private void UpdateButtons()
        {
            bool has = videoPaths.Count > 0;
            btnStart.Enabled = has && !running;
            btnOpen.Enabled = outputDir != null && Directory.Exists(outputDir) && !running;
        }

        private void OpenResults()
        {
            if (outputDir != null && Directory.Exists(outputDir))
            {
                try { Process.Start("explorer.exe", "\"" + outputDir + "\""); }
                catch { }
            }
        }
    }
}
