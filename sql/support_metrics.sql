-- Analytics queries- use SQLite, not production data.
-- Product-level service metrics.
SELECT product, COUNT(*) AS tickets,
       ROUND(AVG(resolution_hours),2) AS mean_resolution_hours,
       ROUND(100.0*AVG(CASE WHEN resolution_hours>sla_hours THEN 1 ELSE 0 END),2) AS sla_breach_pct
FROM tickets GROUP BY product ORDER BY tickets DESC;

-- Weekly volume and moving average across observed weeks.
WITH weekly AS (
  SELECT DATE(opened_at, '-' || ((CAST(STRFTIME('%w',opened_at) AS INTEGER)+6)%7) || ' days') AS week,
         COUNT(*) AS tickets
  FROM tickets GROUP BY week
)
SELECT week,tickets,ROUND(AVG(tickets) OVER (ORDER BY week ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),2) AS rolling_4_week_avg
FROM weekly ORDER BY week;

-- Pareto-style categories and share of total.
SELECT category,COUNT(*) AS tickets,ROUND(100.0*COUNT(*)/SUM(COUNT(*)) OVER(),2) AS share_pct
FROM tickets GROUP BY category ORDER BY tickets DESC;

-- A/B trial sample composition by workflow and priority.
SELECT workflow_group,priority,COUNT(*) AS sample_n,ROUND(AVG(resolution_hours),2) AS mean_hours
FROM tickets GROUP BY workflow_group,priority ORDER BY workflow_group,priority;
