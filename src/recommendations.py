def generate_recommendations(input_data: dict, defect_probability: float) -> list[str]:
    recommendations = []

    if input_data["tool_wear_percent"] > 65:
        recommendations.append(
            "Inspect or replace the cutting tool because tool wear is high."
        )

    if input_data["vibration_mm_s"] > 7:
        recommendations.append(
            "Reduce feed rate or check fixture stability because vibration is elevated."
        )

    if input_data["temperature_c"] > 85:
        recommendations.append(
            "Increase coolant flow or reduce spindle speed because process temperature is high."
        )

    if input_data["spindle_load_percent"] > 85:
        recommendations.append(
            "Reduce cutting depth or feed rate because spindle load is close to the critical range."
        )

    if input_data["coolant_flow_l_min"] < 6:
        recommendations.append(
            "Increase coolant flow to improve thermal stability."
        )

    if input_data["feed_rate_mm_min"] > 600:
        recommendations.append(
            "Check whether the selected feed rate is too aggressive for the current material and tool condition."
        )

    if input_data["material"] == "Titanium" and input_data["temperature_c"] > 75:
        recommendations.append(
            "Titanium machining is thermally demanding; monitor temperature and tool wear carefully."
        )

    if defect_probability >= 0.55 and not recommendations:
        recommendations.append(
            "High defect risk detected. Review the process window and inspect machine condition."
        )

    if not recommendations:
        recommendations.append(
            "Process condition appears stable. Continue monitoring tool wear, vibration, and temperature."
        )

    return recommendations