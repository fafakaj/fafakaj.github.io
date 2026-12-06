// Одностраничное резюме. У проектов с resume: true есть приоритет.
#import "common.typ": *

#show: setup.with(title: "Resume")
#set page(margin: (x: 1.8cm, y: 1.65cm), footer: none)
#set text(size: 10.3pt, fill: luma(15%))
#set par(leading: 0.58em, spacing: 0.6em)
#show heading.where(level: 1): it => block(
  width: 100%, above: 15pt, below: 7pt, sticky: true,
  stroke: (bottom: 0.5pt + luma(70%)), inset: (bottom: 3pt),
  text(size: 12pt, weight: 600, it.body),
)

#let photo = person.at("resume_photo", default: person.at("photo", default: none))
#grid(
  columns: if photo != none { (1fr, auto) } else { (1fr,) },
  column-gutter: 12pt,
  align: horizon,
  {
    text(size: 24pt, weight: 600, person.name)
    v(3pt)
    text(size: 12pt, person.at("resume_title", default: person.role))
    v(6pt)
    contacts-line()
    linebreak()
    text(size: 8.8pt, link(site, underline(site-short)))
  },
  ..if photo != none { (image("/" + photo, width: 58pt, height: 64pt, fit: "cover"),) },
)

#let picked = projects.filter(p => p.at("resume", default: false))
#let selected = if picked.len() > 0 { picked } else { projects }

#if data.education.len() > 0 [
  = Education
  #for e in data.education [
    #strong(link(e.url, e.university)) #h(1fr) #e.period \
    #e.program · #e.track \
    #e.faculty · #e.course
  ]
]

#if selected.len() > 0 [
  = Selected projects
  #for p in selected {
    block(breakable: false, above: 0pt, below: 10pt, {
      strong(link(site + "projects/" + p.slug + "/", p.title))
      if p.at("event", default: none) != none { linebreak(); event-line(p) }
      par(p.at("resume_summary", default: p.summary))
      let stack = p.at("stack", default: ())
      let links = p.at("links", default: ())
      text(size: 8.7pt, fill: luma(28%), {
        stack.join(", ")
        if stack.len() > 0 and links.len() > 0 { h(7pt) }
        links.map(l => link(full-url(l.url), underline(l.label))).join(h(7pt))
      })
    })
  }
]

#if data.skills.len() > 0 [
  = Technical skills
  #for s in data.skills {
    block(above: 0pt, below: 4pt, [#strong(s.group) #h(5pt) #s.items.join(", ")])
  }
]

#let other = achievements.filter(a => not a.at("url", default: "").starts-with("/projects/"))
#if other.len() > 0 [
  = Additional activities
  #for a in other {
    let url = a.at("url", default: none)
    block(below: 2pt, [
      #a.date #h(6pt) #if url != none { link(full-url(url), a.title) } else { a.title }
      #if a.at("result", default: none) != none [ · #a.result]
    ])
  }
]
