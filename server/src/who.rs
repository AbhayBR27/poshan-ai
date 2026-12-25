use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct LmsEntry {
    #[serde(rename = "L")]
    pub l: f64,
    #[serde(rename = "M")]
    pub m: f64,
    #[serde(rename = "S")]
    pub s: f64,
}

#[derive(Debug, Clone)]
pub struct MetricTable {
    keys: Vec<f64>,
    entries: Vec<LmsEntry>,
}

impl MetricTable {
    fn from_map(map: &HashMap<String, LmsEntry>) -> Result<Self, String> {
        let mut pairs: Vec<(f64, LmsEntry)> = map
            .iter()
            .map(|(k, v)| {
                k.parse::<f64>()
                    .map(|kf| (kf, *v))
                    .map_err(|e| format!("Invalid WHO table key '{k}': {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let keys = pairs.iter().map(|p| p.0).collect();
        let entries = pairs.iter().map(|p| p.1).collect();
        Ok(Self { keys, entries })
    }

    fn interpolate(&self, x_val: f64) -> Option<LmsEntry> {
        if !x_val.is_finite() || self.keys.is_empty() || self.keys.len() != self.entries.len() {
            return None;
        }
        let first_key = *self.keys.first()?;
        let last_key = *self.keys.last()?;
        if x_val < first_key || x_val > last_key {
            return None;
        }
        let pos = self.keys.partition_point(|&k| k < x_val);
        if let Some(&exact_k) = self.keys.get(pos) {
            if (exact_k - x_val).abs() == 0.0 {
                return self.entries.get(pos).copied();
            }
        }
        if pos == 0 {
            return self.entries.first().copied();
        }
        let x_low = *self.keys.get(pos - 1)?;
        let x_high = *self.keys.get(pos)?;
        let low = *self.entries.get(pos - 1)?;
        let high = *self.entries.get(pos)?;
        let denom = x_high - x_low;
        if denom.abs() < 1e-15 {
            return Some(low);
        }
        let frac = (x_val - x_low) / denom;
        Some(LmsEntry {
            l: low.l + frac * (high.l - low.l),
            m: low.m + frac * (high.m - low.m),
            s: low.s + frac * (high.s - low.s),
        })
    }
}

#[derive(Debug, Clone)]
pub struct WhoTables {
    pub male_bmi: Vec<LmsEntry>,
    pub female_bmi: Vec<LmsEntry>,
    pub extra_0_24m: HashMap<String, HashMap<String, MetricTable>>,
}

#[derive(Debug, Deserialize)]
struct WhoBmiJson {
    tables: HashMap<String, HashMap<String, LmsEntry>>,
}

#[derive(Debug, Deserialize)]
struct WhoExtraJson {
    tables: HashMap<String, HashMap<String, HashMap<String, LmsEntry>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExtraZScores {
    pub waz: Option<f64>,
    pub laz: Option<f64>,
    pub wlz: Option<f64>,
    pub hcz: Option<f64>,
}

impl WhoTables {
    pub fn load(bmi_path: &Path, extra_0_24m_path: Option<&Path>) -> Result<Self, String> {
        let bmi_bytes = std::fs::read(bmi_path)
            .map_err(|e| format!("Failed to open {}: {e}", bmi_path.display()))?;
        let bmi_json: WhoBmiJson = serde_json::from_slice(&bmi_bytes)
            .map_err(|e| format!("Failed to parse {}: {e}", bmi_path.display()))?;

        let male_bmi = parse_month_table(bmi_json.tables.get("MALE").ok_or("Missing MALE WHO LMS")?)?;
        let female_bmi =
            parse_month_table(bmi_json.tables.get("FEMALE").ok_or("Missing FEMALE WHO LMS")?)?;

        let mut extra_0_24m: HashMap<String, HashMap<String, MetricTable>> = HashMap::new();
        if let Some(ep) = extra_0_24m_path {
            if ep.exists() {
                let extra_bytes = std::fs::read(ep)
                    .map_err(|e| format!("Failed to open {}: {e}", ep.display()))?;
                let parsed: WhoExtraJson = serde_json::from_slice(&extra_bytes)
                    .map_err(|e| format!("Failed to parse {}: {e}", ep.display()))?;
                for (sex, metrics) in &parsed.tables {
                    let mut metric_map = HashMap::new();
                    for (metric_name, tbl) in metrics {
                        metric_map.insert(metric_name.clone(), MetricTable::from_map(tbl)?);
                    }
                    extra_0_24m.insert(sex.to_uppercase(), metric_map);
                }
            }
        }

        Ok(Self {
            male_bmi,
            female_bmi,
            extra_0_24m,
        })
    }

    pub fn months_loaded(&self) -> usize {
        self.male_bmi.len()
    }

    pub fn compute_bmifa_zscore(&self, bmi: f64, age_months: f64, sex: &str) -> Option<f64> {
        if !bmi.is_finite() || bmi <= 0.0 || !age_months.is_finite() || age_months < 0.0 || age_months > 228.0 {
            return None;
        }
        let table = match sex.to_ascii_uppercase().as_str() {
            "MALE" => &self.male_bmi,
            "FEMALE" => &self.female_bmi,
            _ => return None,
        };
        let m_low = (age_months.floor() as usize).min(228);
        let m_high = (age_months.ceil() as usize).min(228);
        let frac = age_months - (m_low as f64);

        let low = *table.get(m_low)?;
        let high = *table.get(m_high)?;
        let l = low.l + frac * (high.l - low.l);
        let m = low.m + frac * (high.m - low.m);
        let s = low.s + frac * (high.s - low.s);
        compute_lms_zscore_from_params(bmi, l, m, s)
    }

    pub fn classify_status(&self, bmi: f64, age_months: f64, sex: &str) -> (&'static str, Option<f64>, &'static str) {
        if age_months <= 60.0 {
            let z = self.compute_bmifa_zscore(bmi, age_months, sex);
            let status = match z {
                Some(zv) if zv < -2.0 => "Underweight",
                Some(zv) if zv <= 2.0 => "Normal",
                Some(zv) if zv <= 3.0 => "Overweight",
                _ => "Obese",
            };
            return (status, z, "WHO Child Growth Standards (0–60 months)");
        }
        if age_months <= 228.0 {
            let z = self.compute_bmifa_zscore(bmi, age_months, sex);
            let status = match z {
                Some(zv) if zv < -2.0 => "Underweight",
                Some(zv) if zv <= 1.0 => "Normal",
                Some(zv) if zv <= 2.0 => "Overweight",
                _ => "Obese",
            };
            return (status, z, "WHO Growth Reference (5–19 years / 61–228 months)");
        }
        let status = if bmi < 18.5 {
            "Underweight"
        } else if bmi < 25.0 {
            "Normal"
        } else if bmi < 30.0 {
            "Overweight"
        } else {
            "Obese"
        };
        (status, None, "WHO Adult BMI Cutoffs (kg/m²)")
    }

    pub fn compute_0_24m_extra_zscores(
        &self,
        sex: &str,
        age_months: f64,
        weight_kg: Option<f64>,
        height_cm: Option<f64>,
        head_circumference_cm: Option<f64>,
    ) -> Option<ExtraZScores> {
        if !age_months.is_finite() || age_months < 0.0 || age_months > 24.0 {
            return None;
        }
        let sex_tables = self.extra_0_24m.get(&sex.to_ascii_uppercase())?;
        if sex_tables.is_empty() {
            return None;
        }

        let calc = |metric: &str, x_val: Option<f64>, y_val: Option<f64>| -> Option<f64> {
            let (Some(x), Some(y)) = (x_val, y_val) else {
                return None;
            };
            let tbl = sex_tables.get(metric)?;
            let lms = tbl.interpolate(x)?;
            let z = compute_lms_zscore_from_params(y, lms.l, lms.m, lms.s)?;
            Some((z * 1000.0).round() / 1000.0)
        };

        let out = ExtraZScores {
            waz: calc("wfa", Some(age_months), weight_kg),
            laz: calc("lfa", Some(age_months), height_cm),
            wlz: calc("wfl", height_cm, weight_kg),
            hcz: calc("hcfa", Some(age_months), head_circumference_cm),
        };
        if out.waz.is_none() && out.laz.is_none() && out.wlz.is_none() && out.hcz.is_none() {
            None
        } else {
            Some(out)
        }
    }
}

fn parse_month_table(raw: &HashMap<String, LmsEntry>) -> Result<Vec<LmsEntry>, String> {
    let mut out = Vec::with_capacity(229);
    for m in 0..=228 {
        let entry = raw
            .get(&m.to_string())
            .ok_or_else(|| format!("Missing month {m} in WHO LMS table"))?;
        out.push(*entry);
    }
    Ok(out)
}

fn lms_to_value(l: f64, m: f64, s: f64, z: f64) -> f64 {
    if l.abs() < 1e-8 {
        m * (s * z).exp()
    } else {
        m * (1.0 + l * s * z).powf(1.0 / l)
    }
}

pub fn compute_lms_zscore_from_params(value: f64, l: f64, m: f64, s: f64) -> Option<f64> {
    if !value.is_finite() || value <= 0.0 || !m.is_finite() || m <= 0.0 || !s.is_finite() || s <= 0.0 || !l.is_finite() {
        return None;
    }
    let mut z = if l.abs() < 1e-8 {
        (value / m).ln() / s
    } else {
        ((value / m).powf(l) - 1.0) / (l * s)
    };
    if z > 3.0 {
        let sd3pos = lms_to_value(l, m, s, 3.0);
        let sd23pos = sd3pos - lms_to_value(l, m, s, 2.0);
        if sd23pos.abs() > 1e-12 {
            z = 3.0 + (value - sd3pos) / sd23pos;
        }
    } else if z < -3.0 {
        let sd3neg = lms_to_value(l, m, s, -3.0);
        let sd23neg = lms_to_value(l, m, s, -2.0) - sd3neg;
        if sd23neg.abs() > 1e-12 {
            z = -3.0 + (value - sd3neg) / sd23neg;
        }
    }
    if z.is_finite() { Some(z) } else { None }
}

pub fn reference_standard_for_age(age_months: f64) -> &'static str {
    if age_months <= 60.0 {
        "WHO Child Growth Standards (0–60 months)"
    } else if age_months <= 228.0 {
        "WHO Growth Reference (5–19 years / 61–228 months)"
    } else {
        "WHO Adult BMI Cutoffs (kg/m²)"
    }
}
