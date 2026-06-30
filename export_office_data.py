import time
import requests
import pandas as pd


BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_hydronic"

# 先导出 2 天看看，不要一上来跑 14 天
N_DAYS = 2
STEP_SECONDS = 900   # 15 min
SCENARIO = {
    "time_period": "typical_heat_day",
    "electricity_price": "dynamic"
}

OUT_ALL = "office_multizone_raw_all.csv"
OUT_SELECTED = "office_multizone_selected.csv"


def payload(resp):
    """兼容 BOPTEST 返回格式：有些响应在 payload 里，有些直接就是 dict。"""
    resp.raise_for_status()
    data = resp.json()
    return data.get("payload", data)


def post_json(url, data=None):
    if data is None:
        data = {}
    return payload(requests.post(url, json=data, timeout=120))


def put_json(url, data=None):
    if data is None:
        data = {}
    return payload(requests.put(url, json=data, timeout=120))


def get_json(url, params=None):
    return payload(requests.get(url, params=params, timeout=120))


def flatten(prefix, obj, out):
    """把嵌套 dict 展平成一层，方便保存 CSV。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_key = f"{prefix}.{k}" if prefix else str(k)
            flatten(new_key, v, out)
    else:
        out[prefix] = obj


def try_print_points(testid):
    """导出前先打印 inputs/measurements，方便你看点位名。"""
    print("\n=== Inputs ===")
    try:
        inputs = get_json(f"{BASE_URL}/inputs/{testid}")
        for k, v in list(inputs.items())[:80]:
            desc = ""
            if isinstance(v, dict):
                desc = v.get("Description", "") or v.get("description", "")
            print(k, ":", desc)
        print(f"Inputs count: {len(inputs)}")
    except Exception as e:
        print("读取 inputs 失败：", e)

    print("\n=== Measurements ===")
    try:
        meas = get_json(f"{BASE_URL}/measurements/{testid}")
        for k, v in list(meas.items())[:80]:
            desc = ""
            if isinstance(v, dict):
                desc = v.get("Description", "") or v.get("description", "")
            print(k, ":", desc)
        print(f"Measurements count: {len(meas)}")
    except Exception as e:
        print("读取 measurements 失败：", e)


def main():
    # 1. 选择 testcase，获得 testid
    print(f"Selecting testcase: {TESTCASE}")
    selected = post_json(f"{BASE_URL}/testcases/{TESTCASE}/select")
    testid = selected.get("testid") or selected.get("testId") or selected.get("id")
    if not testid:
        raise RuntimeError(f"没有拿到 testid，返回内容是：{selected}")
    print("testid =", testid)

    # 2. 设置控制步长
    try:
        print(f"Setting step = {STEP_SECONDS} s")
        put_json(f"{BASE_URL}/step/{testid}", {"step": STEP_SECONDS})
    except Exception as e:
        print("设置 step 失败，可能接口名称不同；先继续运行。错误：", e)

    # 3. 设置场景：typical_heat_day + dynamic price
    try:
        print("Setting scenario:", SCENARIO)
        scenario_ret = put_json(f"{BASE_URL}/scenario/{testid}", SCENARIO)
        print("scenario response:", scenario_ret)
    except Exception as e:
        print("设置 scenario 失败，可能接口名称不同；先继续运行。错误：", e)

    # 4. 设置 forecast 参数，后面可以取未来天气/电价
    try:
        put_json(
            f"{BASE_URL}/forecast_parameters/{testid}",
            {"horizon": 6 * 3600, "interval": STEP_SECONDS}
        )
    except Exception as e:
        print("设置 forecast_parameters 失败，先继续运行。错误：", e)

    # 5. 打印点位，方便你确认变量名
    try_print_points(testid)

    # 6. 开始推进仿真。这里不写控制动作，就是 baseline control。
    rows_all = []
    rows_selected = []
    n_steps = int(N_DAYS * 24 * 3600 / STEP_SECONDS)

    print(f"\nRunning baseline for {N_DAYS} days, {n_steps} steps...")

    for i in range(n_steps):
        # 不传控制变量，表示用 BOPTEST 内置 baseline controller
        obs = post_json(f"{BASE_URL}/advance/{testid}", {})

        # 如果 scenario 到头，BOPTEST 可能返回空
        if obs is None or obs == {}:
            print("BOPTEST returned empty measurements. Stop.")
            break

        flat = {"step": i}
        flatten("", obs, flat)
        rows_all.append(flat)

        # 取 forecast 的当前和未来，用于 RL 状态设计
        forecast_flat = {}
        try:
            fc = get_json(f"{BASE_URL}/forecast/{testid}")
            flatten("forecast", fc, forecast_flat)
        except Exception:
            pass

        # 常用字段。不存在也没关系，后面自动跳过。
        selected_keys = [
            "time",
            "structure_reaTZonNz_y",
            "structure_reaTZonSz_y",
            "weaSta_reaWeaTDryBul_y",
            "weaSta_reaWeaRelHum_y",
            "weaSta_reaWeaWinSpe_y",
            "heating_cooling_reaPProCoo_y",
            "heating_cooling_reaPProHea_y",
            "heating_cooling_reaPPumProCoo_y",
            "heating_cooling_reaPPumProHea_y",
            "bms_reaTProCooSet_y",
            "bms_reaTProHeaSet_y",
        ]

        row_sel = {"step": i}
        for k in selected_keys:
            if k in flat:
                row_sel[k] = flat[k]

        # forecast 里常见变量，名称以 BOPTEST 文档为准
        forecast_keys = [
            "forecast.TDryBul",
            "forecast.HGloHor",
            "forecast.HDirNor",
            "forecast.HDifHor",
            "forecast.PriceElectricPowerDynamic",
            "forecast.PriceElectricPowerHighlyDynamic",
            "forecast.Occupancy[nZ]",
            "forecast.Occupancy[sZ]",
            "forecast.InternalGainsCon[nZ]",
            "forecast.InternalGainsCon[sZ]",
            "forecast.LowerSetp[nZ]",
            "forecast.LowerSetp[sZ]",
            "forecast.UpperSetp[nZ]",
            "forecast.UpperSetp[sZ]",
        ]
        for k in forecast_keys:
            if k in forecast_flat:
                row_sel[k] = forecast_flat[k]

        rows_selected.append(row_sel)

        if i % 20 == 0:
            nz = flat.get("structure_reaTZonNz_y", None)
            sz = flat.get("structure_reaTZonSz_y", None)
            tout = flat.get("weaSta_reaWeaTDryBul_y", None)
            print(f"step={i:04d}, NZ={nz}, SZ={sz}, Tout={tout}")

        time.sleep(0.02)

    # 7. 保存 CSV
    df_all = pd.DataFrame(rows_all)
    df_sel = pd.DataFrame(rows_selected)

    df_all.to_csv(OUT_ALL, index=False, encoding="utf-8-sig")
    df_sel.to_csv(OUT_SELECTED, index=False, encoding="utf-8-sig")

    print("\nSaved:")
    print(" -", OUT_ALL, df_all.shape)
    print(" -", OUT_SELECTED, df_sel.shape)

    print("\nSelected columns:")
    print(list(df_sel.columns))


if __name__ == "__main__":
    main()